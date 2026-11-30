"""Unmerged Delta-RL inside SGLang: frozen base GEMM + FP32-accumulated sparse delta branch.

``install`` runs as SLIME_SGLANG_MODEL_HOOK right after the base model loads (before CUDA
graph capture): it allocates fixed-size CSR buffers per fused projection (FP32 values), initialized to
an empty delta, and wraps each projection's forward so captured graphs contain the branch.
``load_delta_rl`` receives the delta tensors slime sends after every update (routed from
model.load_weights): it rewrites the buffers in place (indices on the first sync / Bandit swaps, values every step).

Tensors use SGLang's fused layout: qkv_proj = [q; k; v] rows, gate_up_proj = [gate; up] rows (Qwen3.5 also
in_proj_qkvz = [in_proj_qkv; in_proj_z], in_proj_ba = [in_proj_b; in_proj_a]); see slime.utils.projection_layout.
Only TP=1 engines are supported.
"""

import json
import os
import types

import torch

from slime.utils import projection_layout as layout
from slime.utils.delta_rl_kernels import csr_add_fp32_


def _wrap(module):
    original = module.forward

    def forward(self, input_, *args, **kwargs):
        output = original(input_, *args, **kwargs)
        tensor = output[0] if isinstance(output, tuple) else output
        csr_add_fp32_(tensor, input_, self.delta_values, self.delta_cols, self.delta_row_ptr)
        return output

    module.forward = types.MethodType(forward, module)


def fused_counts(config, density, targets, layers=None):
    """Coordinates per fused SGLang projection; same layer subset and Hamilton allocation as the trainer."""
    from slime.backends.megatron_utils.delta_rl import allocate_counts

    shapes = layout.projection_shapes(config, targets, layers)
    sizes = {name: out_features * in_features for name, (out_features, in_features) in shapes.items()}
    result = {}
    for name, count in allocate_counts(sizes, density).items():
        layer_prefix, target = name.rsplit(".", 2)[0], name.rsplit(".", 1)[1]  # model.layers.N, q_proj
        fused = f"{layer_prefix}.{layout.sglang_fused(config, target)[0]}"
        result[fused] = result.get(fused, 0) + count
    return result


def install(model, model_config, server_args):
    from slime.backends.megatron_utils.delta_rl import _parse_layer_ranges

    if server_args.tp_size != 1:
        raise ValueError("Unmerged Delta-RL in SGLang currently requires TP=1 engines")
    fused_counts_ = fused_counts(
        model_config.hf_config,
        float(os.environ["SLIME_DELTA_RL_DENSITY"]),
        json.loads(os.environ["SLIME_DELTA_RL_TARGETS"]),
        _parse_layer_ranges(os.environ.get("SLIME_DELTA_RL_LAYERS", "")),
    )
    for fused, count in fused_counts_.items():
        module = model.get_submodule(fused)
        device = module.weight.device
        # TP=1 fused shape; FP8 / quantized methods may store the weight in another layout.
        out_features, module.delta_n_in = module.output_size, module.input_size
        module.register_buffer(
            "delta_row_ptr", torch.zeros(out_features + 1, device=device, dtype=torch.int32), persistent=False
        )
        module.register_buffer("delta_cols", torch.zeros(count, device=device, dtype=torch.int32), persistent=False)
        module.register_buffer(
            "delta_values", torch.zeros(count, device=device, dtype=torch.float32), persistent=False
        )
        _wrap(module)
    model.slime_delta_rl_modules = sorted(fused_counts_)
    # slime pushes the delta through the ordinary weight-update path (flattened buckets -> load_weights):
    # route '<fused>.delta_indices' / '<fused>.delta_values' here and leave everything else to the model.
    original_load_weights = model.load_weights

    def load_weights(weights, *args, **kwargs):
        weights = list(weights)
        delta = [(n, t) for n, t in weights if n.endswith((".delta_indices", ".delta_values"))]
        if delta:
            load_delta_rl(model, delta)
        rest = [(n, t) for n, t in weights if not n.endswith((".delta_indices", ".delta_values"))]
        if rest or not delta:
            return original_load_weights(rest, *args, **kwargs)

    model.load_weights = load_weights


@torch.no_grad()
def load_delta_rl(model, named_tensors):
    """Custom SGLang weight loader: '<fused>.delta_indices' (int32, sorted flat CSR order) / '<fused>.delta_values'."""
    for name, tensor in named_tensors:
        module_name, kind = name.rsplit(".", 1)
        module = model.get_submodule(module_name)
        if kind == "delta_indices":
            indices = tensor.to(device=module.delta_cols.device, dtype=torch.int64)
            if indices.numel() != module.delta_cols.numel():
                raise ValueError(f"{name}: expected {module.delta_cols.numel()} coordinates, got {indices.numel()}")
            n_out = module.delta_row_ptr.numel() - 1
            if indices.numel() and (indices[0] < 0 or indices[-1] >= n_out * module.delta_n_in):
                raise ValueError(f"{name}: coordinate out of bounds")
            if indices.numel() > 1 and not torch.all(indices[1:] > indices[:-1]):
                raise ValueError(f"{name}: coordinates must be strictly sorted and unique")
            rows = indices // module.delta_n_in
            counts = torch.bincount(rows, minlength=n_out)
            module.delta_row_ptr[0].zero_()
            module.delta_row_ptr[1:].copy_(counts.cumsum(0))
            module.delta_cols.copy_(indices % module.delta_n_in)
        elif kind == "delta_values":
            if tensor.numel() != module.delta_values.numel():
                raise ValueError(f"{name}: value count mismatch")
            module.delta_values.copy_(tensor.to(torch.float32))
        else:
            raise ValueError(f"Unknown Delta-RL tensor {name}")

"""LiT (delta-rl): fixed element-sparse adapters for dense Qwen2/Qwen3/Qwen3.5, TP/PP/CP=1.

The native Megatron optimizer owns FP32 main gradients/master weights/moments.
Only delta_rl.values is trainable. Coordinates are checkpointed and included in
actor snapshots so rollout always serves the exact coordinates being trained.
"""

import hashlib
import json
import logging
import math
import os
import re
from pathlib import Path
from types import MethodType, SimpleNamespace

import torch
from torch import nn

from slime.utils import projection_layout as layout
from slime.utils.delta_rl import (
    grouped_metadata,
    selected_weight_grad,
    sparse_delta_add_fp32,
)

logger = logging.getLogger(__name__)
# Qwen3 projections first (their order keys existing checkpoints), then Qwen3.5 Gated DeltaNet projections.
TARGETS = layout.TARGETS


def is_delta_rl_tensor(name):
    return ".delta_rl." in name


def add_delta_rl_arguments(parser):
    parser.add_argument(
        "--delta-rl-density",
        type=float,
        default=0.0,
        help="0 disables LiT/delta-rl; otherwise the fraction of targeted weights that are trainable.",
    )
    parser.add_argument("--delta-rl-target-modules", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument(
        "--delta-rl-layers",
        type=str,
        default=None,
        help="Decoder layers that carry a delta, e.g. '10-23' or '0-23,32-35' (default: all). Density applies to "
        "the targeted weights of these layers only; the other layers stay frozen.",
    )
    parser.add_argument(
        "--delta-rl-backend",
        choices=("compact-h2", "dense-gather", "reference"),
        default="compact-h2",
        help="dense-gather (merged execution only): dv from chunked dense dY^T X on tensor cores, "
        "then a gather of the selected coordinates; same FP32 accumulation as compact-h2.",
    )
    parser.add_argument(
        "--delta-rl-execution",
        choices=("adapter", "merged"),
        default="adapter",
        help="adapter: W0 x + scatter(v) x with FP32 accumulation and one rounding, served unmerged by "
        "SGLang (frozen base + sparse branch); merged: train on bf16(W0 + v) written into the weight "
        "(sub-ULP deltas quantized away).",
    )
    parser.add_argument(
        "--delta-rl-fp8-base",
        action="store_true",
        help="adapter: keep the frozen base as row-wise FP8 128x128 blocks quantized exactly like "
        "tools/convert_hf_to_fp8.py (so trainer and rollout share bit-identical base weights) instead of BF16. "
        "With --fp8-recipe blockwise the transposed copy for dgrad is built per layer in backward and freed right "
        "after; without --fp8-format TE dequantizes each layer to BF16 for its GEMMs (W8A16, GPUs without sm90).",
    )
    parser.add_argument(
        "--delta-rl-output-chunk-size",
        type=int,
        default=0,
        help="0 keeps full logits. N > 0: the output layer returns hidden states and the loss projects "
        "them onto the vocabulary N tokens at a time, recomputing each chunk in backward, so [T, V] logits and "
        "their gradient are never materialized. Supports frozen weights or full TP/CP/PP=1 training with "
        "FP32 wgrad accumulation. Full training also supports PPO without Score Centering; with Score "
        "Centering enabled, requires the fused path (SLIME_FUSED_SC=1).",
    )
    parser.add_argument(
        "--delta-rl-selection",
        choices=("random", "magnitude", "wanda", "fish"),
        default="random",
        help="Coordinate selection rule: random (default, LiT), magnitude (|W|), wanda (|W|*||X||), or fish (FISH Mask).",
    )
    parser.add_argument(
        "--delta-rl-random-seed",
        type=int,
        default=0,
        help="Seed for --delta-rl-selection random (uniform per-projection coordinates).",
    )
    parser.add_argument("--delta-rl-wanda-stats", type=str, default=None)
    parser.add_argument("--delta-rl-fish-stats", type=str, default=None)
    from .delta_rl_kl import add_delta_rl_kl_arguments

    add_delta_rl_kl_arguments(parser)


def _validate_calibration_artifact(args, stats_path, label, flag):
    stats = Path(stats_path or "__missing__")
    if not stats.is_file():
        raise ValueError(f"{label} requires {flag} from training-only calibration")
    manifest_path = stats.with_suffix(".json")
    if not manifest_path.is_file():
        raise ValueError(f"{label} calibration manifest not found: {manifest_path}")
    manifest = json.loads(manifest_path.read_text())
    if (
        manifest["model"] != str(Path(args.hf_checkpoint).resolve())
        or manifest["sha256"] != hashlib.sha256(stats.read_bytes()).hexdigest()
    ):
        raise ValueError(f"{label} calibration does not match the base model or artifact digest")


def validate_delta_rl_args(args):
    density = getattr(args, "delta_rl_density", 0)
    if not math.isfinite(density) or not 0 <= density < 1:
        raise ValueError("--delta-rl-density must be finite and in [0, 1)")
    if getattr(args, "delta_rl_output_chunk_size", 0) < 0:
        raise ValueError("--delta-rl-output-chunk-size must be >= 0")
    from .delta_rl_kl import validate_delta_rl_kl_args

    validate_delta_rl_kl_args(args)
    if not density:
        return
    execution = getattr(args, "delta_rl_execution", "adapter")
    if execution not in ("adapter", "merged"):
        raise ValueError(f"Unsupported --delta-rl-execution {execution!r}; expected 'adapter' or 'merged'")
    if getattr(args, "delta_rl_backend", "compact-h2") == "dense-gather" and execution != "merged":
        raise ValueError("--delta-rl-backend dense-gather only implements --delta-rl-execution merged")
    selection = getattr(args, "delta_rl_selection", "random")
    if selection not in ("random", "magnitude", "wanda", "fish"):
        raise ValueError(
            f"Unsupported --delta-rl-selection {selection!r}; expected 'random', 'magnitude', 'wanda', or 'fish'"
        )
    if selection == "wanda":
        _validate_calibration_artifact(args, getattr(args, "delta_rl_wanda_stats", None), "Wanda", "--delta-rl-wanda-stats")
    if selection == "fish":
        _validate_calibration_artifact(args, getattr(args, "delta_rl_fish_stats", None), "FISH", "--delta-rl-fish-stats")
    if getattr(args, "optimizer", "adam") != "adam":
        raise ValueError("delta-rl integration requires the native Adam optimizer")
    if getattr(args, "lora_rank", 0):
        raise ValueError("delta-rl and LoRA are mutually exclusive")
    if getattr(args, "train_backend", "megatron") != "megatron":
        raise ValueError("delta-rl requires the Megatron backend")
    for key in (
        "tensor_model_parallel_size",
        "pipeline_model_parallel_size",
        "context_parallel_size",
        "expert_model_parallel_size",
        "expert_tensor_parallel_size",
    ):
        if getattr(args, key, 1) != 1:
            raise ValueError(f"delta-rl currently requires {key}=1; data parallelism is supported")
    for key in (
        "sequence_parallel",
        "use_critic",
        "use_kl_loss",
        "use_opd",
        "use_opsm",
        "async_save",
        "use_stateless_adam",
        "use_precision_aware_optimizer",
        "use_megatron_fsdp",
        "use_custom_fsdp",
        "mtp_num_layers",
        "num_experts",
        "freeze_params_name_list",
        "only_train_params_name_list",
        "custom_model_provider_path",
        "sglang_enable_lora",
        "sglang_quantization",
    ):
        if getattr(args, key, None):
            raise ValueError(f"delta-rl integration does not yet support {key}")
    if not (getattr(args, "bf16", False) or getattr(args, "fp16", False)) or not getattr(
        args, "accumulate_allreduce_grads_in_fp32", False
    ):
        raise ValueError("delta-rl requires --bf16 or --fp16 with --accumulate-allreduce-grads-in-fp32")
    adapter = execution == "adapter"
    if adapter:
        # Base weights are never re-sent in adapter mode, but colocated SGLang releases weight memory during
        # training; back them up on CPU so resume restores the real base (as LoRA adapter rollout does).
        args.sglang_enable_weights_cpu_backup = True
    if getattr(args, "fp8", None) and not adapter:
        # FP8 GEMMs re-quantize W every step: a merged sub-ULP update cannot survive, only an unmerged branch can.
        raise ValueError("delta-rl with --fp8-format requires --delta-rl-execution adapter")
    if getattr(args, "delta_rl_fp8_base", False) and not (
        adapter and (not getattr(args, "fp8", None) or getattr(args, "fp8_recipe", None) == "blockwise")
    ):
        # Without --fp8-format TE dequantizes the FP8 base per layer and runs BF16 GEMMs (W8A16, e.g. sm89).
        raise ValueError("--delta-rl-fp8-base requires --delta-rl-execution adapter (and --fp8-recipe blockwise)")
    if getattr(args, "delta_rl_output_chunk_size", 0) and (
        not getattr(args, "use_score_centering", False)
        or getattr(args, "rollout_top_p", 1.0) != 1.0
        or getattr(args, "entropy_coef", 0)
        or getattr(args, "use_rollout_entropy", False)
    ):
        raise ValueError(
            "--delta-rl-output-chunk-size implements only the fused top-k Score Centering loss "
            "(top-p 1.0, entropy_coef 0, no rollout entropy)"
        )
    if getattr(args, "kl_coef", 0) or getattr(args, "update_weight_mode", "full") != "full":
        raise ValueError("delta-rl requires kl_coef=0 and full merged-weight synchronization")
    if not getattr(args, "colocate", False):
        raise ValueError("delta-rl currently requires --colocate")
    if getattr(args, "delta_rl_layers", None):
        layers = _parse_layer_ranges(args.delta_rl_layers)
        if not layers or min(layers) < 0 or max(layers) >= args.num_layers:
            raise ValueError(f"--delta-rl-layers must name layers in [0, {args.num_layers})")
    if len(args.delta_rl_target_modules) != len(set(args.delta_rl_target_modules)) or not args.delta_rl_target_modules:
        raise ValueError("delta-rl targets must be nonempty and unique")
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
    quantized = getattr(config, "quantization_config", None)
    if config.model_type not in ("qwen2", "qwen3", "qwen3_5"):
        raise ValueError("delta-rl supports dense Qwen2 / Qwen3 / Qwen3.5 models")
    if quantized and not (adapter and dict(quantized).get("quant_method") == "fp8"):
        # The frozen rollout base may be an FP8 export of the trained base; the delta stays unmerged.
        raise ValueError("delta-rl supports a quantized --hf-checkpoint only as an FP8 base with adapter execution")
    if getattr(args, "load", None):
        path = Path(args.load)
        if (path / "latest_checkpointed_iteration.txt").exists() or re.fullmatch(r"iter_\d{7}", path.name):
            validate_delta_rl_checkpoint(args, path)
        elif path.resolve() != Path(args.hf_checkpoint).resolve() and not quantized:
            raise ValueError("Fresh delta-rl must load the same base as --hf-checkpoint")


def text_config(args):
    """HF text config of --hf-checkpoint; without one (unit tests) the Qwen3 layout implied by Megatron's args."""
    path = getattr(args, "hf_checkpoint", None)
    if path:
        config = layout.load_text_config(path)
        if hasattr(config, "hidden_size"):
            return config
    return SimpleNamespace(
        hidden_size=args.hidden_size,
        intermediate_size=args.ffn_hidden_size,
        num_attention_heads=args.num_attention_heads,
        num_key_value_heads=args.num_query_groups,
        head_dim=args.kv_channels or args.hidden_size // args.num_attention_heads,
        num_hidden_layers=getattr(args, "num_layers", 0),
        attn_output_gate=getattr(args, "attention_output_gate", False),
    )


def effective_targets(args):
    """--delta-rl-target-modules restricted to projections the model has (e.g. no DeltaNet ones in Qwen3)."""
    present = {name.rsplit(".", 1)[1] for name in layout.projection_shapes(text_config(args))}
    return [target for target in args.delta_rl_target_modules if target in present]


def projection_specs(args, name):
    """Delta-RL's targeted projections of a Megatron module (see projection_rows)."""
    return projection_rows(args, name, args.delta_rl_target_modules)


def projection_rows(args, name, targets):
    """Map canonical HF projections onto Megatron's interleaved GQA/gate-up rows; shared by LiT, LoRA, LoGRA.

    Returns [(target, Megatron rows in HF row order, projection name)] for the given targets. Qwen3.5 Gated
    DeltaNet projections are plain HF linears inside the Megatron layer
    (decoder.layers.L.self_attention.linear_attn.<target>), so their rows are the identity.
    """
    match = re.search(r"decoder\.layers\.(\d+)\.self_attention\.linear_attn\.(\w+)$", name)
    if match is not None:
        layer, target = match.groups()
        if target not in layout.DELTANET or target not in targets:
            return []
        hf_name = f"model.layers.{layer}.linear_attn.{target}"
        shapes = layout.projection_shapes(text_config(args), (target,), {int(layer)})
        return [(target, torch.arange(shapes[hf_name][0]), hf_name)]
    match = re.search(
        r"decoder\.layers\.(\d+)\.(self_attention|mlp)\.(linear_qkv|linear_proj|linear_fc1|linear_fc2)$", name
    )
    if match is None:
        return []
    layer, _, kind = match.groups()
    head_dim = args.kv_channels or args.hidden_size // args.num_attention_heads
    q_size, kv_size = args.num_attention_heads * head_dim, args.num_query_groups * head_dim
    if kind == "linear_qkv":
        # Megatron packs rows per query group: [q heads (and, with --attention-output-gate, their gates); k; v].
        # A gated group is [q_0..q_{n-1}; gate_0..gate_{n-1}] while HF q_proj interleaves [q_h; gate_h] per head.
        gated = 2 if getattr(args, "attention_output_gate", False) else 1
        per_group = args.num_attention_heads // args.num_query_groups
        packed = torch.arange(gated * q_size + 2 * kv_size).reshape(args.num_query_groups, -1)
        q, k, v = packed.split((gated * per_group * head_dim, head_dim, head_dim), dim=1)
        # q[g] is (part, head, dim) in Megatron order; HF order is (head, part, dim).
        q = q.reshape(args.num_query_groups, gated, per_group, head_dim).transpose(1, 2)
        rows = {"q_proj": q.flatten(), "k_proj": k.flatten(), "v_proj": v.flatten()}
    elif kind == "linear_proj":
        rows = {"o_proj": torch.arange(args.hidden_size)}
    elif kind == "linear_fc1":
        rows = {
            "gate_proj": torch.arange(args.ffn_hidden_size),
            "up_proj": torch.arange(args.ffn_hidden_size, 2 * args.ffn_hidden_size),
        }
    else:
        rows = {"down_proj": torch.arange(args.hidden_size)}
    return [
        (target, indices, f"model.layers.{layer}.{layout.section(target)}.{target}")
        for target, indices in rows.items()
        if target in targets
    ]


def _embedding_activation_grad_hook(module, inputs, output):
    if torch.is_grad_enabled():
        output.requires_grad_(True)
    return output


def _flattened_frozen_output_forward(module, input, weight, *args, **kwargs):
    # Preserve native communication while avoiding strided batched GEMV in dX.
    shape = input.shape
    output = type(module)._forward_impl(module, input.reshape(-1, shape[-1]), weight, *args, **kwargs)
    return output.reshape(*shape[:-1], output.shape[-1])


_OUTPUT_WEIGHT = {}


def _hidden_output_forward(module, input, weight, *args, **kwargs):
    # The model returns final hidden states in place of logits; the loss projects them chunk by chunk.
    _OUTPUT_WEIGHT["weight"] = weight
    return input


def output_weight():
    """Vocabulary projection of the last --delta-rl-output-chunk-size forward."""
    return _OUTPUT_WEIGHT["weight"]


def allocate_counts(sizes, density, multipliers=None):
    """Hamilton allocation with integer remainders, exact total floor(density*N). With multipliers, the quota of
    each projection is proportional to size * multiplier instead of size.
    """
    total = sum(sizes.values())
    budget = int(total * density)
    if not total or budget < len(sizes):
        raise ValueError("delta-rl density is too small: each selected projection needs at least one coordinate")
    if multipliers is None:
        counts = {name: budget * size // total for name, size in sizes.items()}
        remainder_order = sorted(sizes, key=lambda name: (-(budget * sizes[name] % total), name))
    else:
        weight = sum(sizes[name] * multipliers[name] for name in sizes)
        quota = {name: budget * sizes[name] * multipliers[name] / weight for name in sizes}
        counts = {name: int(q) for name, q in quota.items()}
        remainder_order = sorted(sizes, key=lambda name: (-(quota[name] - counts[name]), name))
    for name in remainder_order[: budget - sum(counts.values())]:
        counts[name] += 1
    if not all(0 < counts[name] < sizes[name] for name in sizes):
        raise ValueError("delta-rl requires 0 < K < N in each selected projection")
    return counts


class FixedSparseDelta(nn.Module):
    def __init__(self, n_in, n_out, count, *, device=None, dtype=None, backend="compact-h2", execution="adapter"):
        super().__init__()
        if execution not in ("adapter", "merged"):
            raise ValueError(f"Unsupported execution mode {execution!r}; expected 'adapter' or 'merged'")
        self.n_in, self.n_out, self.backend, self.execution = n_in, n_out, backend, execution
        # Adapter execution keeps v in FP32 (the rollout branch reads the same FP32 values), so Megatron's
        # bf16 cast is undone in _apply and the optimizer treats v as an FP32 parameter.
        self.values = nn.Parameter(
            torch.zeros(count, device=device, dtype=torch.float32 if execution == "adapter" else dtype)
        )
        for key, value in dict(
            tensor_model_parallel=False, partition_dim=-1, partition_stride=1, sequence_parallel=False, allreduce=True
        ).items():
            setattr(self.values, key, value)
        self.register_buffer("linear_indices", torch.arange(count, device=device, dtype=torch.int32))
        if execution == "merged":
            # Frozen base values at the selected coordinates; the module weight holds bf16(W0 + v).
            self.register_buffer("base_values", torch.zeros(count, device=device, dtype=dtype))
        self.register_buffer("csr_row_ptr", torch.empty(0, device=device, dtype=torch.int32), persistent=False)
        self.register_buffer("csc_order", torch.empty(0, device=device, dtype=torch.int32), persistent=False)
        self.register_buffer("csc_col_ptr", torch.empty(0, device=device, dtype=torch.int32), persistent=False)
        self.register_buffer("csr_cols", torch.empty(0, device=device, dtype=torch.int32), persistent=False)
        self.register_buffer("csc_rows", torch.empty(0, device=device, dtype=torch.int32), persistent=False)
        self.ready = False

    def _apply(self, fn, recurse=True):
        # Megatron's Float16Module calls model.bfloat16() after injection.
        # Keep adapter values FP32 across dtype casts and device moves.
        super()._apply(fn, recurse=recurse)
        if self.execution == "adapter" and self.values.dtype != torch.float32:
            self.values.data = self.values.data.float()
        return self

    @torch.no_grad()
    def prepare(self):
        indices = self.linear_indices
        if indices.numel() != self.values.numel() or indices.dtype != torch.int32:
            raise ValueError("delta-rl coordinate shape/dtype mismatch")
        if indices.numel() == 0 or indices[0] < 0 or indices[-1] >= self.n_in * self.n_out:
            raise ValueError("delta-rl coordinate out of bounds")
        if not torch.all(indices[1:] > indices[:-1]):
            raise ValueError("delta-rl coordinates must be unique and sorted")
        self.csr_row_ptr, self.csc_order, self.csc_col_ptr = grouped_metadata(indices, self.n_out, self.n_in)
        self.csr_cols = (indices.long() % self.n_in).to(torch.int32)
        self.csc_rows = (indices.long() // self.n_in)[self.csc_order.long()].to(torch.int32)
        self.ready = True

    def forward(self, base_output, x):
        if not self.ready:
            raise RuntimeError("delta-rl support must be initialized after loading base/checkpoint weights")
        if self.execution == "adapter":
            return sparse_delta_add_fp32(
                base_output,
                x,
                self.values,
                self.linear_indices,
                self.csr_row_ptr,
                self.csr_cols,
                self.csc_order,
                self.csc_col_ptr,
                self.csc_rows,
            )
        # Merged: the frozen GEMM already used bf16(W0 + v); only attach the selected-coordinate dW.
        return selected_weight_grad(base_output, x, self.values, self.linear_indices, self.backend)


def _set_activation_dtype_without_delta(module, inp):
    """TE checks every (sub)module parameter against the input dtype; the adapter's FP32 v is not a TE parameter."""
    adapter = module._modules.pop("delta_rl")
    try:
        type(module).set_activation_dtype(module, inp)
    finally:
        module._modules["delta_rl"] = adapter


def _delta_rl_forward_hook(module, inputs, output):
    if isinstance(output, torch.Tensor):  # plain nn.Linear (Qwen3.5 Gated DeltaNet projections)
        return module.delta_rl(output, inputs[0])
    if hasattr(module, "layer_norm_weight"):
        if module.te_return_bias:
            linear, bias, normalized = output
        else:
            (linear, normalized), bias = output
        if type(normalized) is not torch.Tensor:
            # Under FP8 the branch must read the high-precision LayerNorm output, never its quantized copy.
            raise TypeError(f"delta-rl expects a plain LayerNorm output, got {type(normalized).__name__}")
        return module.delta_rl(linear, normalized), bias
    linear, bias = output
    return module.delta_rl(linear, inputs[0]), bias


def selected_layers(args):
    """Layer ids of --delta-rl-layers (all layers when unset)."""
    layers = _parse_layer_ranges(getattr(args, "delta_rl_layers", None) or "")
    return set(range(args.num_layers)) if layers is None else layers


def inject_delta_rl(model, args):
    if not getattr(args, "delta_rl_density", 0):
        return
    layers = selected_layers(args)
    targets = [(name, module, projection_specs(args, name)) for name, module in model.named_modules()]
    targets = [
        (name, module, specs)
        for name, module, specs in targets
        if specs and int(re.search(r"decoder\.layers\.(\d+)\.", name).group(1)) in layers
    ]
    sizes = {
        hf_name: rows.numel() * module.weight.shape[1] for _, module, specs in targets for _, rows, hf_name in specs
    }
    expected = layout.projection_shapes(text_config(args), args.delta_rl_target_modules, layers)
    if {name: out * n_in for name, (out, n_in) in expected.items()} != sizes:
        missing, extra = sorted(set(expected) - set(sizes)), sorted(set(sizes) - set(expected))
        raise ValueError(f"delta-rl projections differ from the HF layout: missing {missing[:4]}, unexpected {extra[:4]}")
    sizes = {name: sizes[name] for name in expected}  # canonical order, as the SGLang plugin builds it
    counts = allocate_counts(sizes, args.delta_rl_density)
    # Hamilton allocation can differ by one entry between otherwise equal layers.
    # Megatron's homogeneous format stacks layer tensors and cannot represent
    # unequal K. Use its native per-layer checkpoint keys (also for optimizer).
    if hasattr(model.decoder, "config"):
        model.decoder.config.hetereogenous_dist_checkpoint = True
    model.requires_grad_(False)
    model.embedding.register_forward_hook(_embedding_activation_grad_hook)
    chunked = getattr(args, "delta_rl_output_chunk_size", 0)
    output_forward = _hidden_output_forward if chunked else _flattened_frozen_output_forward
    model.output_layer._forward_impl = MethodType(output_forward, model.output_layer)
    execution = getattr(args, "delta_rl_execution", "adapter")
    for name, module, specs in targets:
        plain = type(module) is nn.Linear  # Qwen3.5 Gated DeltaNet projections
        if not (plain or type(module).__name__.startswith("TE")) or hasattr(module, "delta_rl"):
            raise ValueError(f"delta-rl requires unmodified Transformer Engine (or plain nn.Linear) linears: {name}")
        module.delta_rl = FixedSparseDelta(
            module.weight.shape[1],
            module.weight.shape[0],
            sum(counts[hf_name] for _, _, hf_name in specs),
            device=module.weight.device,
            dtype=module.weight.dtype,
            backend=args.delta_rl_backend,
            execution=execution,
        )
        module.delta_rl.selection_specs = [(rows, counts[hf_name]) for _, rows, hf_name in specs]
        module.delta_rl.hf_names = [hf_name for _, _, hf_name in specs]
        if hasattr(module, "layer_norm_weight"):
            module.return_layernorm_output = True
        if module.delta_rl.execution == "adapter" and not plain:
            module.set_activation_dtype = MethodType(_set_activation_dtype_without_delta, module)
        module.register_forward_hook(_delta_rl_forward_hook)
    logger.info(
        "delta-rl initialized: %d selected / %d targeted weights, %d projections, backend=%s, execution=%s",
        sum(counts.values()),
        sum(sizes.values()),
        len(sizes),
        args.delta_rl_backend,
        execution,
    )


@torch.no_grad()
def finalize_delta_rl(args, model, *, fresh):
    if not getattr(args, "delta_rl_density", 0):
        return
    import torch.distributed as dist

    distributed = dist.is_initialized()
    selection = getattr(args, "delta_rl_selection", "random")
    wanda = None
    fish_reader = None
    if fresh and selection == "wanda":
        from safetensors.torch import load_file

        wanda = load_file(args.delta_rl_wanda_stats)
    elif fresh and selection == "fish" and (not distributed or dist.get_rank() == 0):
        from safetensors import safe_open

        # Stream one projection's Fisher diagonal at a time to keep host RAM bounded on 8B/9B+ models.
        fish_reader = safe_open(args.delta_rl_fish_stats, framework="pt", device="cpu")
    override = os.environ.get("SLIME_DELTA_RL_OVERRIDE")
    if override and not fresh:
        # Evaluation only: replace the loaded delta values by an exported adapter (delta_rl.safetensors) trained
        # elsewhere with the same base, density, targets and selection; its coordinates must equal the loaded ones.
        from safetensors.torch import load_file

        from .update_weight.common import named_params_and_buffers

        saved = load_file(override)
        tensors = {name: t for name, t in named_params_and_buffers(args, model) if is_delta_rl_tensor(name)}
        if set(saved) != set(tensors):
            raise ValueError("SLIME_DELTA_RL_OVERRIDE tensor names differ from the model's delta-rl tensors")
        for name, tensor in tensors.items():
            if name.endswith("linear_indices"):
                if not torch.equal(saved[name].to(tensor.device), tensor):
                    raise ValueError(f"SLIME_DELTA_RL_OVERRIDE coordinates differ at {name}")
            else:
                tensor.copy_(saved[name].to(tensor.device, tensor.dtype))
        logger.info("delta-rl values replaced from %s (%d tensors)", override, len(tensors))
    try:
        for chunk in model:
            for module in chunk.modules():
                adapter = getattr(module, "delta_rl", None)
                if adapter is None:
                    continue
                if fresh:
                    if not distributed or dist.get_rank() == 0:
                        selected = []
                        for spec_id, (rows, count) in enumerate(adapter.selection_specs):
                            rows = rows.to(module.weight.device)
                            weight = module.weight.index_select(0, rows)
                            hf_name = adapter.hf_names[spec_id]
                            if wanda is not None:
                                from slime.utils.delta_rl_selection import wanda_indices

                                indices = wanda_indices(weight, count, wanda[hf_name]).long()
                            elif fish_reader is not None:
                                from slime.utils.delta_rl_selection import fish_indices

                                fisher = fish_reader.get_tensor(hf_name)
                                indices = fish_indices(
                                    fisher, count, expected_shape=weight.shape, device=weight.device
                                ).long()
                            elif selection == "magnitude":
                                from slime.utils.delta_rl_selection import magnitude_indices

                                indices = magnitude_indices(weight, count).long()
                            else:
                                from slime.utils.delta_rl_selection import random_indices

                                indices = random_indices(
                                    weight.numel(),
                                    count,
                                    getattr(args, "delta_rl_random_seed", 0),
                                    hf_name,
                                    device=weight.device,
                                ).long()
                            selected.append(rows[indices // adapter.n_in] * adapter.n_in + indices % adapter.n_in)
                        adapter.linear_indices.copy_(torch.cat(selected).sort().values.int())
                    if distributed:
                        dist.broadcast(adapter.linear_indices, src=0)
                adapter.prepare()
                if adapter.execution == "merged":
                    flat = module.weight.data.view(-1)
                    index = adapter.linear_indices.long()
                    if fresh:
                        # The HF base is loaded and the delta is zero: record W0 at the support.
                        adapter.base_values.copy_(flat[index])
                    if not torch.equal(flat[index], merged_selected_values(adapter)):
                        raise RuntimeError(
                            "delta-rl merged weight does not equal bf16(W0 + v) at the selected coordinates"
                        )
    finally:
        if fish_reader is not None:
            del fish_reader
    if getattr(args, "delta_rl_fp8_base", False):
        store_frozen_base_fp8(model)
    logger.info(
        "delta-rl %s support %s; CSR/CSC metadata ready",
        selection,
        "selected from loaded base" if fresh else "restored from checkpoint",
    )


_FROZEN_DECODER_LINEAR = re.compile(r"decoder\.layers\.\d+\.(self_attention\.linear_(qkv|proj)|mlp\.linear_fc[12])$")


def block_fp8(weight, block=128):
    """Same arithmetic as tools/convert_hf_to_fp8.py block_fp8 (scale = block amax / 448, divide, cast)."""
    n_out, n_in = weight.shape
    if n_out % block or n_in % block:
        raise ValueError(f"FP8 base needs {block}-aligned weights, got {tuple(weight.shape)}")
    fp8 = torch.finfo(torch.float8_e4m3fn)
    tiles = weight.reshape(n_out // block, block, n_in // block, block)
    amax = tiles.abs().amax(dim=(1, 3), keepdim=True)
    scale = amax.clamp(min=1e-12).to(torch.float32) / fp8.max
    data = (tiles / scale).clamp(min=fp8.min, max=fp8.max).reshape(n_out, n_in).to(torch.float8_e4m3fn)
    return data, scale.reshape(n_out // block, n_in // block)


class _ReleaseColumnwise(torch.autograd.Function):
    """Identity on the module input; its backward runs after the module's dgrad, so it frees the transposed FP8
    weight that TE built for it. Peak extra memory is one layer's transpose instead of the whole model's.
    """

    @staticmethod
    def forward(ctx, x, weight):
        ctx.weight = weight
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        ctx.weight.update_usage(rowwise_usage=True, columnwise_usage=False)
        return grad, None


def _release_columnwise_pre_hook(module, args):
    if torch.is_grad_enabled() and args[0].requires_grad:
        return (_ReleaseColumnwise.apply(args[0], module.weight), *args[1:])


def store_frozen_base_fp8(model):
    """Store every frozen decoder linear as row-wise FP8 (see --delta-rl-fp8-base / --lora-fp8-base).

    All of them, not only the adapted ones: an untouched projection (e.g. attention in an MLP-only run) would
    otherwise keep its BF16 weight plus TE's cached FP8 copy, quantized with TE's own power-of-2 scales instead of
    the rollout checkpoint's.
    """
    for chunk in model:
        for name, module in chunk.named_modules():
            if getattr(module, "delta_rl", None) is not None or (
                _FROZEN_DECODER_LINEAR.search(name) and type(module).__name__.startswith("TE")
            ):
                _store_base_fp8(module)
    torch.cuda.empty_cache()


@torch.no_grad()
def _store_base_fp8(module):
    import transformer_engine_torch as tex
    from transformer_engine.pytorch.tensor.float8_blockwise_tensor import Float8BlockQuantizer

    weight = module.weight
    data, scale = block_fp8(weight.detach())
    quantizer = Float8BlockQuantizer(
        fp8_dtype=tex.DType.kFloat8E4M3,
        rowwise=True,
        columnwise=False,
        block_scaling_dim=2,
        force_pow_2_scales=False,
        amax_epsilon=0.0,
    )
    fp8 = quantizer(weight.detach())
    fp8._rowwise_data.copy_(data.view(torch.uint8))
    fp8._rowwise_scale_inv.copy_(scale)
    del module._parameters["weight"]
    module.weight = nn.Parameter(fp8, requires_grad=False)
    module.register_forward_pre_hook(_release_columnwise_pre_hook)


def merged_selected_values(adapter):
    # Same arithmetic as rollout export: FP32 sum of BF16 W0 and BF16 values, rounded once.
    return (adapter.base_values.float() + adapter.values.detach().float()).to(adapter.base_values.dtype)


def delta_rl_modules(model):
    for chunk in model:
        if isinstance(chunk, FixedSparseDelta):  # bare adapters (unit tests); no owning weight
            yield None, chunk
            continue
        for module in chunk.modules():
            adapter = getattr(module, "delta_rl", None)
            if adapter is not None:
                yield module, adapter


@torch.no_grad()
def sync_merged_delta_rl_weights(args, model):
    """After each optimizer step, write bf16(W0 + v) into the frozen weights used by training and rollout."""
    if not getattr(args, "delta_rl_density", 0) or getattr(args, "delta_rl_execution", "adapter") != "merged":
        return
    for module, adapter in delta_rl_modules(model):
        module.weight.data.view(-1)[adapter.linear_indices.long()] = merged_selected_values(adapter)


def _sglang_layout(args, name, adapter, linear_indices=None):
    """(fused SGLang module, sorted int32 linear indices in its layout, permutation of v into that order).

    SGLang stacks [q; k; v], [gate; up] (and Qwen3.5's [in_proj_qkv; in_proj_z], [in_proj_b; in_proj_a]) rows in
    HF order; Megatron interleaves q/k/v rows per query group. Every projection of the layer occupies its rows of
    the fused module whether targeted or not, and one fused module may gather several Megatron modules (Qwen3.5
    DeltaNet: in_proj_qkv and in_proj_z are separate linears); delta_rl_rollout_tensors concatenates those.
    linear_indices overrides adapter.linear_indices (e.g. the CPU snapshot while the trainer is offloaded).
    """
    config = text_config(args)
    layer = int(re.search(r"decoder\.layers\.(\d+)\.", name).group(1))
    specs = projection_specs(args, name)
    fused = {layout.sglang_fused(config, target)[0] for target, _, _ in specs}
    if len(fused) != 1:
        raise ValueError(f"{name}: projections {[s[0] for s in specs]} span several SGLang modules {fused}")
    fused = fused.pop()
    members = {}
    for hf_name, (out_features, _) in layout.projection_shapes(config, layout.TARGETS, {layer}).items():
        target = hf_name.rsplit(".", 1)[1]
        module, shard = layout.sglang_fused(config, target)
        if module == fused:
            members[shard] = (target, out_features)
    first_row, offset = {}, 0
    for shard in sorted(members):
        target, out_features = members[shard]
        first_row[target] = offset
        offset += out_features
    flat = (adapter.linear_indices if linear_indices is None else linear_indices).long()
    device = flat.device
    fused_row = torch.full((adapter.n_out,), -1, dtype=torch.long, device=device)
    for target, rows, _ in specs:
        fused_row[rows.to(device)] = first_row[target] + torch.arange(rows.numel(), device=device)
    rows = fused_row[flat // adapter.n_in]
    if (rows < 0).any():
        raise ValueError(f"{name}: selected coordinates outside the targeted projections")
    fused_flat = rows * adapter.n_in + flat % adapter.n_in
    order = fused_flat.argsort()
    return f"model.layers.{layer}.{fused}", fused_flat[order].to(torch.int32), order


def _parse_layer_ranges(spec):
    """'5-25' / '0-4,26-35' -> set of layer ids; empty -> None (all layers)."""
    if not spec.strip():
        return None
    layers = set()
    for part in spec.split(","):
        lo, _, hi = part.strip().partition("-")
        layers.update(range(int(lo), int(hi or lo) + 1))
    return layers


def _lookup_snapshot_delta(weights, name):
    """Resolve delta snapshot tensors regardless of DDP/Float16Module wrapper nesting."""
    for prefix in (f"module.module.{name}.delta_rl.", f"module.{name}.delta_rl.", f"{name}.delta_rl."):
        if prefix + "linear_indices" in weights:
            return weights[prefix + "linear_indices"], weights[prefix + "values"]
    raise KeyError(f"Missing delta-rl snapshot tensors for {name}")


def delta_rl_rollout_tensors(args, model, weights=None):
    """Unmerged rollout: '<fused>.delta_indices' / '<fused>.delta_values' (FP32) per SGLang projection.

    Indices are resent every sync (they are small), so a restarted or memory-released engine always holds the
    current coordinates. weights is the trainer's CPU snapshot (named_params_and_buffers names); pass it when the
    trainer is offloaded, since its GPU memory is then paused and must not be read.
    """
    parts = {}
    device = torch.cuda.current_device()
    # Evaluation-only ablation: SLIME_DELTA_RL_EVAL_LAYERS="5-25" or "0-4,26-35" serves the delta of those decoder
    # layers only (the others get zero values), to measure where a trained delta matters. Never set it in training.
    keep = _parse_layer_ranges(os.environ.get("SLIME_DELTA_RL_EVAL_LAYERS", ""))
    for chunk in model:
        for name, module in chunk.named_modules():
            adapter = getattr(module, "delta_rl", None)
            if not isinstance(adapter, FixedSparseDelta):
                continue
            while name.startswith("module."):
                name = name.removeprefix("module.")
            if weights is None:
                linear_indices, values = adapter.linear_indices, adapter.values.detach()
            else:
                linear_indices, values = _lookup_snapshot_delta(weights, name)
            if getattr(adapter, "sglang_layout", None) is None:
                fused, indices, order = _sglang_layout(args, name, adapter, linear_indices.to(device))
                adapter.sglang_layout = fused, indices.cpu(), order.cpu()
            fused, indices, order = adapter.sglang_layout
            values = values.to(device).float()[order.to(device)].contiguous()
            if keep is not None and int(re.search(r"decoder\.layers\.(\d+)\.", name).group(1)) not in keep:
                values = torch.zeros_like(values)
            parts.setdefault(fused, []).append((indices.to(device), values))
    tensors = []
    for fused, pieces in parts.items():
        indices = torch.cat([piece[0] for piece in pieces])
        values = torch.cat([piece[1] for piece in pieces])
        if len(pieces) > 1:  # several Megatron linears feed one fused SGLang projection
            order = indices.argsort()
            indices, values = indices[order], values[order].contiguous()
        tensors.append((f"{fused}.delta_indices", indices))
        tensors.append((f"{fused}.delta_values", values))
    return tensors


@torch.no_grad()
def merge_delta_rl_weight(args, name, base, weights):
    if not getattr(args, "delta_rl_density", 0) or not name.endswith(".weight"):
        return base
    if getattr(args, "delta_rl_execution", "adapter") == "merged":
        # Training already holds bf16(W0 + v) in this weight; it is sent unchanged.
        return base
    module_name = name.removesuffix(".weight")
    if not projection_specs(args, module_name):
        return base
    prefix = module_name + ".delta_rl."
    # Missing selected state must fail, never silently send frozen base weights.
    values = weights[prefix + "values"].to(device=base.device, dtype=torch.float32)
    indices = weights[prefix + "linear_indices"].to(device=base.device, dtype=torch.long)
    if values.shape != indices.shape:
        raise ValueError("delta-rl snapshot has mismatched values and coordinates")
    merged = base.clone()
    flat = merged.view(-1)
    flat[indices] = (flat[indices].float() + values).to(base.dtype)
    return merged


def delta_rl_metadata(args):
    base = Path(args.hf_checkpoint).resolve()
    revision = base / ".cache/huggingface/download/config.json.metadata"
    execution = getattr(args, "delta_rl_execution", "adapter")
    selection = getattr(args, "delta_rl_selection", "random")
    selection_names = {
        "random": "fixed-random",
        "magnitude": "fixed-magnitude",
        "wanda": "fixed-wanda",
        "fish": "fixed-fish",
    }
    metadata = {
        "format_version": 1,
        "method": "delta-rl",
        "selection": selection_names[selection],
        "density": args.delta_rl_density,
        "targets": sorted(effective_targets(args)),
        **({"layers": sorted(selected_layers(args))} if getattr(args, "delta_rl_layers", None) else {}),
        "backend": args.delta_rl_backend,
        "execution": {"merged": "merged-bf16-weight", "adapter": "unmerged-sparse-adapter"}[execution],
        "base_model": str(base),
        "base_revision": revision.read_text().splitlines()[0] if revision.exists() else None,
        "base_config": json.loads((base / "config.json").read_text()),
        "layout": "megatron-qwen3-packed",
        "grad_accumulation": "fp32",
        "checkpoint_layout": "per-layer",
        "weight_decay_on_values": bool(getattr(args, "weight_decay", 0)),
    }
    if selection == "random":
        metadata["random_seed"] = getattr(args, "delta_rl_random_seed", 0)
    elif selection == "wanda":
        metadata["calibration_sha256"] = hashlib.sha256(Path(args.delta_rl_wanda_stats).read_bytes()).hexdigest()
    elif selection == "fish":
        metadata["calibration_sha256"] = hashlib.sha256(Path(args.delta_rl_fish_stats).read_bytes()).hexdigest()
    return metadata


@torch.no_grad()
def save_delta_gradients(args, model, optimizer, rollout_id):
    """SLIME_DEBUG_DELTA_GRADS=1: save every projection's synchronized selected-coordinate gradient for this step
    to <SLIME_RUN_DIR>/delta_grads/step_XXXX.safetensors (rank 0; coordinates in the first file). Random selection
    samples each matrix uniformly, so per-layer norms and step-to-step direction consistency can be read offline.
    """
    if os.environ.get("SLIME_DEBUG_DELTA_GRADS") != "1" or not getattr(args, "delta_rl_density", 0):
        return
    import torch.distributed as dist
    from safetensors.torch import save_file

    from slime.utils.delta_rl_selection import gather_selected_gradients

    named = [
        (name.removeprefix("module.").removeprefix("module."), module.delta_rl)
        for chunk in model
        for name, module in chunk.named_modules()
        if isinstance(getattr(module, "delta_rl", None), FixedSparseDelta)
    ]
    gradients = gather_selected_gradients([adapter.values for _, adapter in named], optimizer)
    if dist.is_initialized() and dist.get_rank() != 0:
        return
    out = Path(os.environ["SLIME_RUN_DIR"]) / "delta_grads"
    out.mkdir(parents=True, exist_ok=True)
    tensors = {f"{name}.grad": gradient.detach().float().cpu() for (name, _), gradient in zip(named, gradients)}
    if not any(out.glob("step_*.safetensors")):
        tensors.update({f"{name}.linear_indices": adapter.linear_indices.cpu() for name, adapter in named})
    save_file(tensors, out / f"step_{rollout_id:04d}.safetensors")


def checkpoint_directory(args, path):
    path = Path(path)
    if (path / "latest_checkpointed_iteration.txt").is_file():
        iteration = (path / "latest_checkpointed_iteration.txt").read_text().strip()
        if getattr(args, "ckpt_step", None) is not None:
            iteration = str(args.ckpt_step)
        path = path / (f"iter_{int(iteration):07d}" if iteration.isdigit() else iteration)
    return path


def validate_delta_rl_checkpoint(args, path):
    metadata_file = checkpoint_directory(args, path) / "slime_delta_rl.json"
    enabled = bool(getattr(args, "delta_rl_density", 0))
    if metadata_file.exists() != enabled:
        raise ValueError("Checkpoint delta-rl/full/LoRA mode differs from current configuration")
    if enabled and json.loads(metadata_file.read_text()) != delta_rl_metadata(args):
        raise ValueError("delta-rl checkpoint base, density, targets or backend differ from current configuration")


def save_delta_rl_adapter(args, model, iteration):
    if not getattr(args, "delta_rl_density", 0):
        return
    import torch.distributed as dist
    from safetensors.torch import save_file

    from .update_weight.common import named_params_and_buffers

    if dist.is_initialized() and dist.get_rank() != 0:
        return
    path = Path(args.save) / f"iter_{iteration:07d}"
    path.mkdir(parents=True, exist_ok=True)
    tensors = {
        name: tensor.detach().cpu().contiguous()
        for name, tensor in named_params_and_buffers(args, model)
        if is_delta_rl_tensor(name)
    }
    save_file(tensors, path / "delta_rl.safetensors")
    (path / "slime_delta_rl.json").write_text(json.dumps(delta_rl_metadata(args), indent=2) + "\n")

"""Unmerged LoRA inside SGLang for models whose projections SGLang's LoRA cannot serve (Qwen3.5 / Qwen3.8: the
Gated DeltaNet in_proj_b / in_proj_a).

``install`` runs as SLIME_SGLANG_MODEL_HOOK right after the base model loads (before CUDA graph capture). For every
fused SGLang projection with a targeted member it allocates A [R, in] and B [out, R] (R = sum of the members' ranks,
zero-initialized, base dtype) and wraps the forward as y + B (A x). slime ships '<fused>.lora_A' / '<fused>.lora_B'
after every update (lora.lora_rollout_tensors): A stacks the members' A in shard order; B places each member's
alpha/r-scaled B (HF row order) at its rows of the fused output and its rank columns, zeros elsewhere. Every
linear of the fused module keeps its frozen base; only TP=1 engines are supported.
"""

import json
import os
import types

import torch
from torch.nn import functional as F

from slime.utils import projection_layout as layout


def fused_ranks(config, ranks):
    """{fused SGLang module: total rank} from the trainer's resolved {projection name: rank}."""
    result = {}
    for name, rank in ranks.items():
        layer_prefix, target = name.rsplit(".", 2)[0], name.rsplit(".", 1)[1]
        fused = f"{layer_prefix}.{layout.sglang_fused(config, target)[0]}"
        result[fused] = result.get(fused, 0) + rank
    return result


def _wrap(module):
    original = module.forward

    def forward(self, input_, *args, **kwargs):
        output = original(input_, *args, **kwargs)
        tensor = output[0] if isinstance(output, tuple) else output
        tensor.add_(F.linear(F.linear(input_, self.lora_A), self.lora_B))
        return output

    module.forward = types.MethodType(forward, module)


def install(model, model_config, server_args):
    if server_args.tp_size != 1:
        raise ValueError("The slime LoRA rollout plugin currently requires TP=1 engines")
    ranks = fused_ranks(model_config.hf_config, json.loads(os.environ["SLIME_LORA_RANKS"]))
    for fused, rank in ranks.items():
        module = model.get_submodule(fused)
        device, dtype = module.weight.device, model_config.dtype
        module.register_buffer(
            "lora_A", torch.zeros(rank, module.input_size, device=device, dtype=dtype), persistent=False
        )
        module.register_buffer(
            "lora_B", torch.zeros(module.output_size, rank, device=device, dtype=dtype), persistent=False
        )
        _wrap(module)
    model.slime_lora_modules = sorted(ranks)
    original_load_weights = model.load_weights

    def load_weights(weights, *args, **kwargs):
        weights = list(weights)
        lora = [(n, t) for n, t in weights if n.endswith((".lora_A", ".lora_B"))]
        if lora:
            load_lora(model, lora)
        rest = [(n, t) for n, t in weights if not n.endswith((".lora_A", ".lora_B"))]
        if rest or not lora:
            return original_load_weights(rest, *args, **kwargs)

    model.load_weights = load_weights


@torch.no_grad()
def load_lora(model, named_tensors):
    for name, tensor in named_tensors:
        module_name, kind = name.rsplit(".", 1)
        buffer = getattr(model.get_submodule(module_name), kind)
        if tensor.shape != buffer.shape:
            raise ValueError(f"{name}: expected shape {tuple(buffer.shape)}, got {tuple(tensor.shape)}")
        buffer.copy_(tensor)

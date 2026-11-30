"""Canonical LoRA for dense Qwen3, TP/PP/CP=1, with merged rollout weights.

Adapters are children of the original TE linears, preserving base checkpoint names.
For fused LayerNormLinear we consume TE's normalized output, rather than applying
the adapter to the unnormalized residual stream. No base parameter is mutated.
"""

import contextlib
import json
import logging
import math
import os
import re
from pathlib import Path
from types import MethodType

import torch
from torch import nn
from torch.nn import functional as F

logger = logging.getLogger(__name__)
from slime.utils import projection_layout as layout

# Qwen3 projections, then Qwen3.5 Gated DeltaNet ones; targets a model lacks are dropped in validate_lora_args.
TARGETS = layout.TARGETS


def is_lora_parameter(name):
    return ".lora.adapters." in name


def add_lora_arguments(parser):
    parser.add_argument("--lora-rank", type=int, default=0, help="0 disables LoRA; any positive integer enables it.")
    parser.add_argument("--lora-alpha", type=float, default=None, help="Defaults to twice each adapter's rank.")
    parser.add_argument("--lora-target-modules", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument(
        "--lora-rank-pattern",
        type=str,
        default=None,
        help="JSON file mapping full HF module-name regexes to positive ranks.",
    )
    parser.add_argument(
        "--lora-init-seed",
        type=int,
        default=None,
        help="Seed for the A initialisation only (default: the global --seed stream). The global RNG is restored "
        "afterwards, so everything else still follows --seed.",
    )
    parser.add_argument(
        "--lora-rollout",
        choices=("merged", "adapter"),
        default="merged",
        help="merged: send bf16(W + scale*BA) to SGLang (small deltas round away); adapter: keep the base frozen "
        "in SGLang and serve the LoRA adapter unmerged, computing W x + scale*B(A x) like training.",
    )
    parser.add_argument(
        "--lora-fp8-base",
        action="store_true",
        help="adapter rollout: keep the frozen base as row-wise FP8 blocks quantized like tools/convert_hf_to_fp8.py "
        "(serve the matching FP8 --hf-checkpoint); TE dequantizes per layer for BF16 GEMMs (W8A16).",
    )


def validate_lora_args(args):
    rank = getattr(args, "lora_rank", 0)
    if rank < 0:
        raise ValueError("--lora-rank must be nonnegative")
    if not rank:
        if getattr(args, "lora_rank_pattern", None) or getattr(args, "lora_alpha", None) is not None:
            raise ValueError("LoRA alpha/rank patterns require --lora-rank > 0")
        return
    alpha = getattr(args, "lora_alpha", None)
    if alpha is not None and (not math.isfinite(alpha) or alpha <= 0):
        raise ValueError("--lora-alpha must be finite and positive")
    for key in (
        "tensor_model_parallel_size",
        "pipeline_model_parallel_size",
        "context_parallel_size",
        "expert_model_parallel_size",
        "expert_tensor_parallel_size",
    ):
        if getattr(args, key, 1) != 1:
            raise ValueError(f"LoRA currently requires {key}=1; data parallelism is supported")
    for key in (
        "sequence_parallel",
        "use_critic",
        "use_kl_loss",
        "use_opd",
        "use_opsm",
        "async_save",
        "fp8_param_gather",
        "use_stateless_adam",
        "use_megatron_fsdp",
        "use_custom_fsdp",
        "mtp_num_layers",
        "num_experts",
        "freeze_params_name_list",
        "only_train_params_name_list",
        "custom_model_provider_path",
    ):
        if getattr(args, key, None):
            raise ValueError(f"LoRA integration does not yet support {key}")
    if getattr(args, "kl_coef", 0):
        raise ValueError("LoRA integration currently requires kl_coef=0")
    if getattr(args, "update_weight_mode", "full") != "full":
        raise ValueError("LoRA requires full merged-weight synchronization")
    if not getattr(args, "colocate", True):
        raise ValueError("This LoRA integration currently requires --colocate")
    if getattr(args, "sglang_quantization", None):
        raise ValueError("LoRA rollout requires an unquantized SGLang base")
    if getattr(args, "lora_rollout", "merged") == "merged" and getattr(args, "sglang_enable_lora", False):
        raise ValueError("Merged LoRA rollout sends full weights; use --lora-rollout adapter for SGLang adapters")
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(args.hf_checkpoint, trust_remote_code=True)
    quantized = getattr(config, "quantization_config", None)
    adapter = getattr(args, "lora_rollout", "merged") == "adapter"
    if config.model_type not in ("qwen2", "qwen3", "qwen3_5") or (
        quantized and not (adapter and dict(quantized).get("quant_method") == "fp8")
    ):
        # The frozen rollout base may be an FP8 export of the trained base when the adapter is served unmerged.
        raise ValueError(
            "This LoRA integration supports dense Qwen2/Qwen3/Qwen3.5 models (an FP8 base only with adapter rollout)"
        )
    text = layout.text_config(config)
    shapes = layout.projection_shapes(text, args.lora_target_modules)
    present = {name.rsplit(".", 1)[1] for name in shapes}
    args.lora_target_modules = [target for target in args.lora_target_modules if target in present]
    if getattr(args, "lora_fp8_base", False) and not adapter:
        raise ValueError("--lora-fp8-base requires --lora-rollout adapter")
    if getattr(args, "fp8", None):
        # FP8 GEMMs (TE) run only the frozen base; the low-rank branch stays BF16 on the high-precision input.
        # A merged update would be re-quantized into W every step, so the adapter must stay unmerged.
        if not adapter:
            raise ValueError("LoRA with --fp8-format requires --lora-rollout adapter")
        if getattr(args, "lora_fp8_base", False) and getattr(args, "fp8_recipe", None) != "blockwise":
            raise ValueError("--lora-fp8-base with --fp8-format requires --fp8-recipe blockwise")
    if getattr(args, "delta_rl_output_chunk_size", 0) and (
        not getattr(args, "use_score_centering", False)
        or getattr(args, "rollout_top_p", 1.0) != 1.0
        or getattr(args, "entropy_coef", 0)
        or getattr(args, "use_rollout_entropy", False)
    ):
        raise ValueError("--delta-rl-output-chunk-size implements only the fused top-k Score Centering loss")
    patterns = {}
    if args.lora_rank_pattern:
        patterns = json.loads(Path(args.lora_rank_pattern).read_text())
        if not isinstance(patterns, dict):
            raise ValueError("LoRA rank pattern must be a JSON object")
        for pattern, value in patterns.items():
            re.compile(pattern)
            if type(value) is not int or value <= 0:
                raise ValueError(f"Invalid rank for {pattern}: {value}")
    # Resolve once on the driver; workers need not re-read a changing file.
    args.lora_resolved_ranks = {}
    used = set()
    for name in shapes:
        matches = [p for p in patterns if re.fullmatch(p, name)]
        if len(matches) > 1:
            raise ValueError(f"Overlapping LoRA rank patterns for {name}: {matches}")
        used.update(matches)
        args.lora_resolved_ranks[name] = patterns[matches[0]] if matches else rank
    if used != set(patterns):
        raise ValueError(f"LoRA rank patterns match no selected modules: {set(patterns) - used}")
    # SGLang's LoRA cannot serve the Qwen3.5 DeltaNet in_proj_b / in_proj_a; slime_plugins.sglang_lora serves the
    # unmerged adapter of hybrid models on every fused projection instead.
    args.lora_rollout_plugin = adapter and layout.is_hybrid(text)
    if adapter:
        # Base weights are never re-sent in adapter mode (SGLang LoRA or the plugin), but colocated SGLang
        # releases weight memory during training; back them up on CPU so resume restores the real base.
        args.sglang_enable_weights_cpu_backup = True
    if adapter and not args.lora_rollout_plugin:
        # One unmerged adapter ("policy") on a frozen base, replaced after every update.
        args.sglang_enable_lora = True
        args.sglang_max_lora_rank = max(args.lora_resolved_ranks.values())
        args.sglang_lora_target_modules = list(args.lora_target_modules)
        args.sglang_max_loras_per_batch = 1
    load_path = Path(args.load) if getattr(args, "load", None) else None
    if load_path is not None:
        if (load_path / "latest_checkpointed_iteration.txt").exists() or re.fullmatch(r"iter_\d{7}", load_path.name):
            validate_lora_checkpoint(args, load_path)
        elif load_path.resolve() != Path(args.hf_checkpoint).resolve() and not quantized:
            raise ValueError("A fresh LoRA run must load the same base as --hf-checkpoint")


class LowRankBranch(nn.Module):
    def __init__(self, in_features, out_features, rank, alpha, *, device=None, dtype=None):
        super().__init__()
        self.A = nn.Parameter(torch.empty(rank, in_features, device=device, dtype=dtype))
        self.B = nn.Parameter(torch.zeros(out_features, rank, device=device, dtype=dtype))
        self.scale = alpha / rank
        self.scale_is_power_of_two = math.frexp(self.scale)[0] == 0.5
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
        for param in self.parameters():
            param.tensor_model_parallel = False
            param.partition_dim = -1
            param.partition_stride = 1
            param.sequence_parallel = False
            param.allreduce = True

    def forward(self, x):
        hidden = F.linear(x, self.A)
        if self.scale == 1:
            return F.linear(hidden, self.B)
        if self.scale_is_power_of_two:
            # Scale the rank-sized activation rather than the wide output.
            # Powers of two preserve binary significands; other alpha/r values
            # retain the original order to avoid introducing extra rounding.
            return F.linear(hidden * self.scale, self.B)
        return F.linear(hidden, self.B) * self.scale


class CanonicalLoRA(nn.Module):
    def __init__(self, in_features, out_features, specs, *, device=None, dtype=None):
        super().__init__()
        self.out_features = out_features
        self.adapters = nn.ModuleDict()
        # Each branch's B rows follow Megatron's (sorted) row order; see hf_rows for the HF order.
        specs = [(target, indices.sort().values, *rest) for target, indices, *rest in specs]
        for target, indices, rank, alpha, _ in specs:
            self.adapters[target] = LowRankBranch(in_features, len(indices), rank, alpha, device=device, dtype=dtype)
            self.register_buffer(f"indices_{target}", indices.to(device=device), persistent=False)
        # Canonical rows are contiguous within each GQA group (one group for
        # gate/up and ordinary projections). Assemble by views and concatenation:
        # index_add needlessly atomically scatters every long-sequence activation
        # and copies the entire output for each independent adapter.
        self.groups = max(1 + int(((indices[1:] - indices[:-1]) != 1).sum()) for _, indices, *_ in specs)
        if out_features % self.groups:
            raise ValueError("LoRA row layout does not divide into equal groups")
        group_width = out_features // self.groups
        segments = []
        for target, indices, *_ in specs:
            indices = indices.cpu()
            width = len(indices) // self.groups
            offset = int(indices[0])
            expected = (
                torch.arange(self.groups)[:, None] * group_width + torch.arange(width)[None, :] + offset
            ).flatten()
            if not torch.equal(indices, expected) or offset + width > group_width:
                raise ValueError("Unsupported noncanonical LoRA row layout")
            segments.append((offset, width, target))
        self.layout = []
        position = 0
        for offset, width, target in sorted(segments):
            if offset < position:
                raise ValueError("Overlapping LoRA projection rows")
            if offset > position:
                self.layout.append((offset - position, None))
            self.layout.append((width, target))
            position = offset + width
        if position < group_width:
            self.layout.append((group_width - position, None))

        # Packing parameters is much cheaper than concatenating long-sequence
        # activations. Preserve every projection's independent A/B parameters;
        # the zero blocks only combine their execution, not their factorization.
        self.packed_rank = sum(branch.A.shape[0] for branch in self.adapters.values())
        self.packed_offsets = {}
        offset = 0
        for target, branch in self.adapters.items():
            self.packed_offsets[target] = offset
            offset += branch.A.shape[0]
        scales = [branch.scale for branch in self.adapters.values()]
        self.common_scale = scales[0] if all(s == scales[0] for s in scales) else None
        # Large ranks make the zero blocks expensive. Nonbinary scaling keeps
        # the original operation order. Both cases retain the general path.
        self.pack_projections = (
            len(self.adapters) > 1
            and self.packed_rank <= 128
            and self.common_scale is not None
            and math.frexp(self.common_scale)[0] == 0.5
        )

    def forward(self, x):
        if self.pack_projections and x.is_cuda and x.dtype == torch.bfloat16:
            return self.packed_forward(x)
        return self.unpacked_forward(x)

    def packed_forward(self, x):
        """Combine independent projections into two GEMMs with zero-block B.

        Summing input gradients in one GEMM changes BF16 rounding compared with
        separate branches; this is mathematically equivalent, not bitwise equal.
        """
        if len(self.adapters) == 1:
            return self.unpacked_forward(x)
        branches = list(self.adapters.values())
        if (
            os.environ.get("SLIME_FUSED_LORA_PACK", "0") == "1"
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and len(branches) in (2, 3)
            and [target for _, target in self.layout] == list(self.adapters)
            and len({branch.A.shape[0] for branch in branches}) == 1
            and all(p.is_contiguous() for branch in branches for p in (branch.A, branch.B))
        ):
            from slime.utils.lora_pack import pack_lora

            a, b = pack_lora(self.groups, *(p for branch in branches for p in (branch.A, branch.B)))
            return F.linear(F.linear(x, a) * self.common_scale, b)
        a = torch.cat([branch.A for branch in self.adapters.values()], dim=0)
        pieces = []
        for width, target in self.layout:
            if target is None:
                pieces.append(a.new_zeros((self.groups, width, self.packed_rank)))
            else:
                branch = self.adapters[target]
                b = branch.B.reshape(self.groups, width, -1)
                start = self.packed_offsets[target]
                pieces.append(F.pad(b, (start, self.packed_rank - start - b.shape[-1])))
        b = torch.cat(pieces, dim=1).reshape(self.out_features, self.packed_rank)
        hidden = F.linear(x, a)
        if self.common_scale is not None:
            hidden = hidden * self.common_scale
        else:
            scales = [branch.scale for branch in self.adapters.values() for _ in range(branch.A.shape[0])]
            hidden = hidden * hidden.new_tensor(scales)
        return F.linear(hidden, b)

    def unpacked_forward(self, x):
        if len(self.layout) == 1 and self.layout[0][1] is not None:
            return self.adapters[self.layout[0][1]](x)
        pieces = []
        for width, target in self.layout:
            shape = (*x.shape[:-1], self.groups, width)
            pieces.append(x.new_zeros(shape) if target is None else self.adapters[target](x).reshape(shape))
        return torch.cat(pieces, dim=-1).flatten(-2)


def _specs(args, module_name):
    """[(target, Megatron rows in HF row order, rank, alpha, projection name)] of a Megatron module."""
    from .delta_rl import projection_rows

    specs = []
    for target, indices, hf_name in projection_rows(args, module_name, args.lora_target_modules):
        rank = args.lora_resolved_ranks[hf_name]
        alpha = args.lora_alpha if args.lora_alpha is not None else 2 * rank
        specs.append((target, indices, rank, alpha, hf_name))
    return specs


def hf_rows(indices):
    """Branch B rows in HF order: a branch keeps its rows in Megatron (sorted) order, so for HF row j it is row
    hf_rows(indices)[j]. The identity except for Qwen3.5's gated q_proj ([q; gate] per head in HF, [q heads;
    gate heads] per group in Megatron)."""
    return indices.argsort().argsort()


def _lora_forward_hook(module, inputs, output):
    if isinstance(output, torch.Tensor):  # plain nn.Linear (Qwen3.5 Gated DeltaNet projections)
        return output + module.lora(inputs[0])
    if hasattr(module, "layer_norm_weight"):
        # MCore wraps TE's (linear, normalized) in ((linear, normalized), None)
        # when bias is disabled. It forwards the TE tuple unchanged with bias.
        if module.te_return_bias:
            linear, bias, normalized = output
        else:
            (linear, normalized), bias = output
        if type(normalized) is not torch.Tensor:
            # Under FP8 the branch must read the high-precision LayerNorm output, never its quantized copy.
            raise TypeError(f"LoRA expects a plain LayerNorm output, got {type(normalized).__name__}")
        return linear + module.lora(normalized), bias
    linear, bias = output
    return linear + module.lora(inputs[0]), bias


def _embedding_activation_grad_hook(module, inputs, output):
    # Reentrant full-layer recomputation needs an input requiring gradients.
    # The embedding weight stays frozen; only its output activation participates.
    if torch.is_grad_enabled():
        output.requires_grad_(True)
    return output


def _flattened_frozen_output_forward(module, input, weight, *args, **kwargs):
    """Keep the native frozen head's forward/backward GEMMs two-dimensional.

    MCore's LinearWithFrozenWeight.backward calls grad_output.matmul(weight).
    With a strided [sequence, batch, vocab] gradient, PyTorch may dispatch a
    batch of sequence-length GEMVs instead of one GEMM. Full training already
    flattens this gradient. Reshape outside the native autograd Function so its
    backward receives a 2D gradient, preserving its communication semantics.
    """
    shape = input.shape
    output = type(module)._forward_impl(module, input.reshape(-1, shape[-1]), weight, *args, **kwargs)
    return output.reshape(*shape[:-1], output.shape[-1])


def inject_lora(model, args):
    if not getattr(args, "lora_rank", 0):
        return
    model.requires_grad_(False)
    model.embedding.register_forward_hook(_embedding_activation_grad_hook)
    if not hasattr(model.output_layer, "_forward_impl"):
        raise ValueError("LoRA requires a Megatron ColumnParallelLinear output layer")
    if getattr(args, "delta_rl_output_chunk_size", 0):
        from .delta_rl import _hidden_output_forward

        # The loss projects final hidden states onto the frozen vocabulary in chunks (see loss.py).
        model.output_layer._forward_impl = MethodType(_hidden_output_forward, model.output_layer)
    else:
        model.output_layer._forward_impl = MethodType(_flattened_frozen_output_forward, model.output_layer)
    count = 0
    init_seed = getattr(args, "lora_init_seed", None)
    rng = contextlib.nullcontext()
    if init_seed is not None:
        rng = torch.random.fork_rng(devices=[torch.cuda.current_device()] if torch.cuda.is_available() else [])
    with rng:
        if init_seed is not None:
            torch.manual_seed(init_seed)
        count = _inject_lora_modules(model, args)
    if count != len(args.lora_resolved_ranks):
        raise ValueError(f"Expected {len(args.lora_resolved_ranks)} LoRA adapters, injected {count}")
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    logger.info(
        "LoRA initialized: %d adapters, %d trainable / %d total parameters (%.3f%%)",
        count,
        trainable,
        total,
        100 * trainable / total,
    )


def _inject_lora_modules(model, args):
    count = 0
    for name, module in list(model.named_modules()):
        specs = _specs(args, name)
        if not specs:
            continue
        if hasattr(module, "lora"):
            raise ValueError(f"LoRA was already injected into {name}")
        if not (type(module) is nn.Linear or type(module).__name__.startswith("TE")):
            raise ValueError(f"LoRA requires Transformer Engine (or plain nn.Linear) linear layers: {name}")
        module.lora = CanonicalLoRA(
            module.weight.shape[1],
            module.weight.shape[0],
            specs,
            device=module.weight.device,
            dtype=module.weight.dtype,
        )
        if hasattr(module, "layer_norm_weight"):
            module.return_layernorm_output = True
        module.register_forward_hook(_lora_forward_hook)
        count += len(specs)
    return count


def finalize_lora(args, model):
    """After the base is loaded (fresh or resumed): optionally store the frozen base as FP8."""
    if getattr(args, "lora_rank", 0) and getattr(args, "lora_fp8_base", False):
        from .delta_rl import store_frozen_base_fp8

        store_frozen_base_fp8(model)


@torch.no_grad()
def merge_lora_weight(args, name, base, weights):
    """Build a temporary merged weight from the same actor snapshot as the base."""
    if not getattr(args, "lora_rank", 0) or not name.endswith(".weight"):
        return base
    prefix = name.removesuffix(".weight")
    specs = _specs(args, prefix)
    if not specs:
        return base
    merged = base.float().clone()
    for target, indices, rank, alpha, _ in specs:
        key = f"{prefix}.lora.adapters.{target}"
        a = weights[f"{key}.A"].to(device=base.device, dtype=torch.float32)
        b = weights[f"{key}.B"].to(device=base.device, dtype=torch.float32)[hf_rows(indices).to(base.device)]
        merged.index_add_(0, indices.to(base.device), (b @ a) * (alpha / rank))
    return merged.to(base.dtype)


def lora_metadata(args):
    revision_path = Path(args.hf_checkpoint) / ".cache/huggingface/download/config.json.metadata"
    return {
        "format_version": 1,
        "base_model": str(Path(args.hf_checkpoint).resolve()),
        "base_revision": revision_path.read_text().splitlines()[0] if revision_path.exists() else None,
        "base_config": json.loads((Path(args.hf_checkpoint) / "config.json").read_text()),
        "ranks": args.lora_resolved_ranks,
        "alpha": args.lora_alpha,
        "targets": sorted(args.lora_target_modules),
        "dropout": 0.0,
        "variant": "canonical",
    } | ({"rollout": "unmerged-adapter"} if getattr(args, "lora_rollout", "merged") == "adapter" else {})


def validate_lora_checkpoint(args, path):
    path = Path(path)
    if (path / "latest_checkpointed_iteration.txt").is_file():
        iteration = (path / "latest_checkpointed_iteration.txt").read_text().strip()
        if getattr(args, "ckpt_step", None) is not None:
            iteration = str(args.ckpt_step)
        path = path / (f"iter_{int(iteration):07d}" if iteration.isdigit() else iteration)
    metadata_file = path / "slime_lora.json"
    enabled = bool(getattr(args, "lora_rank", 0))
    if metadata_file.exists() != enabled:
        raise ValueError("Checkpoint LoRA/full-training mode differs from current configuration")
    if enabled and json.loads(metadata_file.read_text()) != lora_metadata(args):
        raise ValueError("LoRA checkpoint base model, rank, alpha or targets differ from current configuration")


def save_lora_adapter(args, model, iteration):
    """Supplement the native resumable checkpoint with a portable PEFT adapter."""
    if not getattr(args, "lora_rank", 0):
        return
    import torch.distributed as dist

    from .update_weight.common import named_params_and_buffers

    if dist.get_rank() != 0:
        return
    path = Path(args.save) / f"iter_{iteration:07d}"
    path.mkdir(parents=True, exist_ok=True)
    export_peft_adapter(args, dict(named_params_and_buffers(args, model)), path / "adapter")
    (path / "slime_lora.json").write_text(json.dumps(lora_metadata(args), indent=2) + "\n")


LORA_ROLLOUT_ADAPTER = "policy"


@torch.no_grad()
def lora_rollout_tensors(args, model, weights=None):
    """'<fused>.lora_A' / '<fused>.lora_B' per fused SGLang projection for slime_plugins.sglang_lora (hybrid models).

    A stacks the targeted members' A in shard order; B holds each member's alpha/r-scaled B (HF row order) at its
    rows of the fused output and its rank columns. weights is the trainer's CPU snapshot (named_params_and_buffers
    names); pass it when the trainer is offloaded."""
    from .delta_rl import text_config

    config = text_config(args)
    device = torch.cuda.current_device()
    members = {}  # fused -> {shard: (A, B in HF row order, scaled)}
    for chunk in model:
        for name, module in chunk.named_modules():
            if not isinstance(getattr(module, "lora", None), CanonicalLoRA):
                continue
            while name.startswith("module."):
                name = name.removeprefix("module.")
            layer = int(re.search(r"decoder\.layers\.(\d+)\.", name).group(1))
            for target, indices, rank, alpha, _ in _specs(args, name):
                if weights is None:
                    branch = module.lora.adapters[target]
                    a, b = branch.A.detach(), branch.B.detach()
                else:
                    key = f"module.module.{name}.lora.adapters.{target}"
                    a, b = weights[f"{key}.A"], weights[f"{key}.B"]
                a, b = a.to(device).float(), b.to(device).float()[hf_rows(indices).to(device)] * (alpha / rank)
                fused, shard = layout.sglang_fused(config, target)
                members.setdefault(f"model.layers.{layer}.{fused}", {})[shard] = (a, b)
    tensors = []
    for fused, shards in members.items():
        layer = int(fused.split(".")[2])
        module = fused.split(".", 3)[3]
        rows, out_features = {}, 0
        for hf_name, (out, _) in layout.projection_shapes(config, layout.TARGETS, {layer}).items():
            target_module, shard = layout.sglang_fused(config, hf_name.rsplit(".", 1)[1])
            if target_module == module:
                rows[shard] = out
        first = {shard: sum(rows[s] for s in rows if s < shard) for shard in rows}
        out_features = sum(rows.values())
        rank = sum(a.shape[0] for a, _ in shards.values())
        a_full = torch.cat([shards[shard][0] for shard in sorted(shards)])
        b_full = torch.zeros(out_features, rank, device=device)
        column = 0
        for shard in sorted(shards):
            a, b = shards[shard]
            b_full[first[shard] : first[shard] + b.shape[0], column : column + a.shape[0]] = b
            column += a.shape[0]
        dtype = torch.bfloat16 if args.bf16 else torch.float16
        tensors.append((f"{fused}.lora_A", a_full.to(dtype).contiguous()))
        tensors.append((f"{fused}.lora_B", b_full.to(dtype).contiguous()))
    return tensors


def export_peft_adapter(args, weights, adapter_dir):
    """Write a PEFT adapter from Megatron-named LoRA tensors (checkpoint export and unmerged rollout sync)."""
    from safetensors.torch import save_file

    tensors = {}
    ranks, alphas = {}, {}
    for name in weights:
        if not name.endswith(".weight"):
            continue
        prefix = name.removesuffix(".weight")
        for target, indices, rank, alpha, hf_name in _specs(args, prefix):
            ranks[hf_name] = rank
            alphas[hf_name] = alpha
            key = f"{prefix}.lora.adapters.{target}"
            tensors[f"base_model.model.{hf_name}.lora_A.weight"] = weights[f"{key}.A"].detach().cpu().contiguous()
            tensors[f"base_model.model.{hf_name}.lora_B.weight"] = (
                weights[f"{key}.B"].detach().cpu()[hf_rows(indices)].contiguous()
            )
    adapter_dir = Path(adapter_dir)
    adapter_dir.mkdir(parents=True, exist_ok=True)
    save_file(tensors, adapter_dir / "adapter_model.safetensors")
    config = {
        "peft_type": "LORA",
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "base_model_name_or_path": str(Path(args.hf_checkpoint).resolve()),
        "r": args.lora_rank,
        "lora_alpha": args.lora_alpha or 2 * args.lora_rank,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": args.lora_target_modules,
        "rank_pattern": ranks,
        "alpha_pattern": alphas,
        "use_rslora": False,
    }
    (adapter_dir / "adapter_config.json").write_text(json.dumps(config, indent=2) + "\n")

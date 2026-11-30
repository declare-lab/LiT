"""LoRA correctness independent of Megatron/CUDA, including nonstandard ranks."""

import json
from argparse import Namespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from slime.backends.megatron_utils.lora import (
    TARGETS,
    CanonicalLoRA,
    LowRankBranch,
    _embedding_activation_grad_hook,
    _flattened_frozen_output_forward,
    _lora_forward_hook,
    _specs,
    merge_lora_weight,
    validate_lora_args,
)


def args_for(rank, targets=TARGETS):
    return Namespace(
        lora_rank=rank,
        lora_alpha=2 * rank,
        lora_target_modules=targets,
        hidden_size=12,
        kv_channels=4,
        num_attention_heads=4,
        num_query_groups=2,
        ffn_hidden_size=20,
        lora_resolved_ranks={
            f"model.layers.0.{'self_attn' if t in TARGETS[:4] else 'mlp'}.{t}": rank for t in targets
        },
    )


@pytest.mark.parametrize("rank", [1, 7, 16, 64, 128, 256])
@pytest.mark.parametrize(
    "kind,in_size,out_size",
    [
        ("self_attention.linear_qkv", 12, 32),
        ("self_attention.linear_proj", 16, 12),
        ("mlp.linear_fc1", 12, 40),
        ("mlp.linear_fc2", 20, 12),
    ],
)
def test_merge_and_gradients(rank, kind, in_size, out_size):
    torch.manual_seed(42)
    args = args_for(rank)
    prefix = f"module.module.decoder.layers.0.{kind}"
    specs = _specs(args, prefix)
    adapter = CanonicalLoRA(in_size, out_size, specs, dtype=torch.float64)
    base = torch.randn(out_size, in_size, dtype=torch.float64)
    x = torch.randn(2, 3, in_size, dtype=torch.float64, requires_grad=True)
    assert torch.count_nonzero(adapter(x)) == 0
    # Nonzero B exercises both A/B gradients and detects wrong GQA/gate-up order.
    for branch in adapter.adapters.values():
        nn.init.normal_(branch.B, std=0.1)
    weights = {f"{prefix}.lora.{name}": p for name, p in adapter.named_parameters()}
    original = base.clone()
    merged = merge_lora_weight(args, prefix + ".weight", base, weights)
    actual = F.linear(x, base) + adapter(x)
    torch.testing.assert_close(actual, F.linear(x, merged), rtol=2e-5, atol=2e-5)
    torch.testing.assert_close(base, original, rtol=0, atol=0)
    actual.square().mean().backward()
    assert x.grad is not None and x.grad.isfinite().all()
    for param in adapter.parameters():
        assert param.grad is not None and param.grad.isfinite().all() and param.grad.abs().sum() > 0


def test_gqa_indices_and_independent_adapters():
    specs = _specs(args_for(7), "decoder.layers.0.self_attention.linear_qkv")
    assert specs[0][1].tolist() == list(range(8)) + list(range(16, 24))
    assert specs[1][1].tolist() == list(range(8, 12)) + list(range(24, 28))
    assert specs[2][1].tolist() == list(range(12, 16)) + list(range(28, 32))
    adapter = CanonicalLoRA(12, 32, specs)
    assert adapter.adapters.q_proj.A is not adapter.adapters.k_proj.A


@pytest.mark.parametrize("scale", [0.125, 0.5, 1.0, 2.0, 4.0, 32 / 7])
def test_rank_sized_scaling_preserves_values_and_gradients(scale):
    branch = LowRankBranch(12, 20, 7, 7 * scale, dtype=torch.float64)
    nn.init.normal_(branch.B)
    x = torch.randn(3, 2, 12, dtype=torch.float64, requires_grad=True)
    dy = torch.randn(3, 2, 20, dtype=torch.float64)
    old = F.linear(F.linear(x, branch.A), branch.B) * branch.scale
    new = branch(x)
    torch.testing.assert_close(old, new, rtol=0, atol=0)
    for a, b in zip(
        torch.autograd.grad(old, (x, *branch.parameters()), dy),
        torch.autograd.grad(new, (x, *branch.parameters()), dy),
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_fused_norm_hook_uses_normalized_input():
    args = args_for(7, ("q_proj",))
    adapter = CanonicalLoRA(12, 32, _specs(args, "decoder.layers.0.self_attention.linear_qkv"))
    nn.init.normal_(adapter.adapters.q_proj.B)
    module = Namespace(layer_norm_weight=True, te_return_bias=False, lora=adapter)
    residual = torch.randn(2, 12) * 10
    normalized = F.normalize(residual, dim=-1)
    linear = torch.randn(2, 32)
    output, bias = _lora_forward_hook(module, (residual,), ((linear, normalized), None))
    torch.testing.assert_close(output, linear + adapter(normalized))
    assert bias is None


def test_subset_and_per_projection_ranks():
    args = args_for(7, ("q_proj", "v_proj"))
    args.lora_resolved_ranks["model.layers.0.self_attn.v_proj"] = 3
    specs = _specs(args, "decoder.layers.0.self_attention.linear_qkv")
    adapter = CanonicalLoRA(12, 32, specs)
    assert adapter.adapters.q_proj.A.shape == (7, 12)
    assert adapter.adapters.v_proj.A.shape == (3, 12)
    assert "k_proj" not in adapter.adapters


def test_disabled_merge_is_identity():
    base = torch.randn(3, 4)
    assert merge_lora_weight(Namespace(lora_rank=0), "layer.weight", base, {}) is base


@pytest.mark.parametrize("batch", [1, 3])
def test_frozen_output_head_uses_2d_native_autograd_and_preserves_gradients(batch):
    layers = pytest.importorskip("megatron.core.tensor_parallel.layers")

    class Head:
        def _forward_impl(self, input, weight, **kwargs):
            self.native_shape = input.shape
            return layers.LinearWithFrozenWeight.apply(input, weight, None, False, None)

    head = Head()
    x = torch.randn(7, batch, 12, dtype=torch.float64, requires_grad=True)
    weight = torch.randn(31, 12, dtype=torch.float64)
    # Strided gradients exercise the frozen head's problematic 3D matmul path.
    dy = torch.randn(31, batch, 7, dtype=torch.float64).permute(2, 1, 0)
    expected = F.linear(x, weight)
    actual = _flattened_frozen_output_forward(head, x, weight)
    assert head.native_shape == (7 * batch, 12)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    grad = torch.autograd.grad(actual, x, dy)[0]
    ref = torch.autograd.grad(expected, x, dy)[0]
    torch.testing.assert_close(grad, ref, rtol=1e-12, atol=1e-12)
    assert weight.grad is None


@pytest.mark.parametrize(
    "targets", [TARGETS, ("q_proj",), ("k_proj",), ("v_proj",), ("q_proj", "v_proj"), ("gate_proj",), ("up_proj",)]
)
def test_assembly_matches_legacy_values_and_all_gradients(targets):
    from scripts.local.benchmark_lora_kernels import legacy

    for kind, n_in, n_out in (("self_attention.linear_qkv", 12, 32), ("mlp.linear_fc1", 12, 40)):
        args = args_for(7, targets)
        specs = _specs(args, "decoder.layers.0." + kind)
        if not specs:
            continue
        adapter = CanonicalLoRA(n_in, n_out, specs, dtype=torch.float64)
        for branch in adapter.adapters.values():
            nn.init.normal_(branch.B)
        x = torch.randn(3, 2, n_in, dtype=torch.float64, requires_grad=True)
        dy = torch.randn(3, 2, n_out, dtype=torch.float64)
        inputs = (x, *adapter.parameters())
        old, new = legacy(adapter, x), adapter(x)
        torch.testing.assert_close(old, new, rtol=0, atol=0)
        old_grads = torch.autograd.grad(old, inputs, dy)
        new_grads = torch.autograd.grad(new, inputs, dy)
        for a, b in zip(old_grads, new_grads, strict=True):
            torch.testing.assert_close(a, b, rtol=0, atol=0)


def test_frozen_embedding_reentrant_checkpoint_and_score_centering():
    from torch.utils.checkpoint import checkpoint

    from slime.utils.score_centering import score_centering_correction

    embedding = nn.Embedding(16, 12).requires_grad_(False)
    embedding.register_forward_hook(_embedding_activation_grad_hook)
    adapter = LowRankBranch(12, 16, 7, 14)
    nn.init.normal_(adapter.B, std=0.1)
    x = embedding(torch.tensor([1, 2, 3]))
    logits = checkpoint(adapter, x, use_reentrant=True)
    logp = logits.log_softmax(-1)[:, :8]
    sampler = torch.full_like(logp, -3.0)
    correction, _, _ = score_centering_correction(logp, sampler)
    correction.mean().backward()
    assert embedding.weight.grad is None
    for param in adapter.parameters():
        assert param.grad is not None and param.grad.isfinite().all() and param.grad.abs().sum() > 0


@pytest.mark.parametrize(
    "overrides",
    [
        {"lora_rank": -1},
        {"lora_alpha": 0},
        {"lora_alpha": float("nan")},
        {"tensor_model_parallel_size": 2},
        {"pipeline_model_parallel_size": 2},
        {"context_parallel_size": 2},
        {"use_critic": True},
        {"async_save": True},
        {"sequence_parallel": True},
        {"use_kl_loss": True},
    ],
)
def test_unsupported_configs_fail_before_model_load(overrides):
    args = args_for(7)
    vars(args).update(overrides)
    with pytest.raises(ValueError):
        validate_lora_args(args)


def _local_config_args(tmp_path, patterns):
    config = tmp_path / "base"
    config.mkdir()
    (config / "config.json").write_text(json.dumps({"model_type": "qwen3", "num_hidden_layers": 2}))
    pattern_path = tmp_path / "ranks.json"
    pattern_path.write_text(json.dumps(patterns))
    return Namespace(
        lora_rank=64,
        lora_alpha=None,
        lora_target_modules=list(TARGETS),
        lora_rank_pattern=str(pattern_path),
        hf_checkpoint=str(config),
    )


def test_rank_pattern_resolution(tmp_path):
    args = _local_config_args(
        tmp_path, {r"model\.layers\.0\.self_attn\.q_proj": 7, r"model\.layers\.[0-9]+\.mlp\.down_proj": 128}
    )
    validate_lora_args(args)
    assert args.lora_resolved_ranks["model.layers.0.self_attn.q_proj"] == 7
    assert args.lora_resolved_ranks["model.layers.1.self_attn.q_proj"] == 64
    assert args.lora_resolved_ranks["model.layers.1.mlp.down_proj"] == 128


@pytest.mark.parametrize("patterns", [{"no_match": 7}, {".*": 8, ".*q_proj": 4}, {".*": 0}, {".*": True}])
def test_bad_rank_patterns_rejected(tmp_path, patterns):
    with pytest.raises(ValueError):
        validate_lora_args(_local_config_args(tmp_path, patterns))


def test_checkpoint_metadata_guards_rank_alpha_and_base(tmp_path):
    from slime.backends.megatron_utils.lora import lora_metadata, validate_lora_checkpoint

    args = _local_config_args(tmp_path, {})
    validate_lora_args(args)
    checkpoint = tmp_path / "checkpoint"
    path = checkpoint / "iter_0000001"
    path.mkdir(parents=True)
    (checkpoint / "latest_checkpointed_iteration.txt").write_text("1")
    (path / "slime_lora.json").write_text(json.dumps(lora_metadata(args)))
    validate_lora_checkpoint(args, checkpoint)
    args.lora_resolved_ranks["model.layers.0.self_attn.q_proj"] = 7
    with pytest.raises(ValueError):
        validate_lora_checkpoint(args, checkpoint)
    validate_lora_args(args)
    args.lora_alpha = 64
    with pytest.raises(ValueError):
        validate_lora_checkpoint(args, checkpoint)
    with pytest.raises(ValueError):
        validate_lora_checkpoint(Namespace(lora_rank=0), checkpoint)


@pytest.mark.parametrize("rank", [1, 7, 16, 64])
@pytest.mark.parametrize("targets", [TARGETS, ("q_proj", "v_proj"), ("gate_proj",), ("q_proj", "k_proj")])
def test_packing_independent_ranks_targets_and_all_gradients(rank, targets):
    torch.manual_seed(937)
    args = args_for(rank, targets)
    if "v_proj" in targets:
        args.lora_resolved_ranks["model.layers.0.self_attn.v_proj"] = rank + 2
    for kind, ni, no in [("self_attention.linear_qkv", 12, 32), ("mlp.linear_fc1", 12, 40)]:
        specs = _specs(args, "decoder.layers.0." + kind)
        if not specs:
            continue
        adapter = CanonicalLoRA(ni, no, specs, dtype=torch.float64)
        for branch in adapter.adapters.values():
            nn.init.normal_(branch.B)
        x = torch.randn(3, 2, ni, dtype=torch.float64, requires_grad=True)
        dy = torch.randn(3, 2, no, dtype=torch.float64)
        eager, combined = adapter.unpacked_forward(x), adapter.packed_forward(x)
        torch.testing.assert_close(eager, combined, atol=1e-11, rtol=1e-11)
        eager_grad = torch.autograd.grad(eager, (x, *adapter.parameters()), dy)
        combined_grad = torch.autograd.grad(combined, (x, *adapter.parameters()), dy)
        for old, new in zip(eager_grad, combined_grad, strict=True):
            torch.testing.assert_close(old, new, atol=1e-11, rtol=1e-11)

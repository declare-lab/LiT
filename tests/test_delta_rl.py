"""LiT (delta-rl) numerical, support, checkpoint and rollout snapshot contracts."""

import json
from argparse import Namespace
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from slime.backends.megatron_utils.delta_rl import (
    FixedSparseDelta,
    _delta_rl_forward_hook,
    allocate_counts,
    delta_rl_metadata,
    finalize_delta_rl,
    inject_delta_rl,
    merge_delta_rl_weight,
    projection_specs,
    validate_delta_rl_args,
    validate_delta_rl_checkpoint,
)


def args_for(**kwargs):
    defaults = dict(
        delta_rl_density=0.1,
        delta_rl_target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        delta_rl_backend="reference",
        delta_rl_execution="merged",
        delta_rl_selection="random",
        delta_rl_random_seed=42,
        hidden_size=12,
        kv_channels=4,
        num_attention_heads=4,
        num_query_groups=2,
        ffn_hidden_size=20,
        num_layers=1,
    )
    return Namespace(**(defaults | kwargs))


def test_exact_allocation():
    sizes = {"q": 50, "k": 10, "v": 10, "mlp": 201}
    counts = allocate_counts(sizes, 0.13)
    assert sum(counts.values()) == int(sum(sizes.values()) * 0.13)
    assert all(0 < counts[n] < sizes[n] for n in sizes)


def test_native_injection_selects_loaded_weights_and_freezes_base():
    class TEFakeLinear(nn.Module):
        def __init__(self, n_in, n_out):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(n_out, n_in))

        def forward(self, x):
            return F.linear(x, self.weight), None

    model = nn.Module()
    model.embedding = nn.Embedding(4, 12)
    model.output_layer = TEFakeLinear(12, 4)
    model.decoder = nn.Module()
    layer = nn.Module()
    layer.self_attention = nn.Module()
    layer.self_attention.linear_qkv = TEFakeLinear(12, 32)
    layer.self_attention.linear_proj = TEFakeLinear(16, 12)
    layer.mlp = nn.Module()
    layer.mlp.linear_fc1 = TEFakeLinear(12, 40)
    layer.mlp.linear_fc2 = TEFakeLinear(20, 12)
    model.decoder.layers = nn.ModuleList([layer])
    args = args_for(delta_rl_target_modules=["q_proj", "v_proj", "up_proj"])
    inject_delta_rl(model, args)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(".weight"):
                p.copy_(torch.arange(p.numel()).reshape_as(p))
    finalize_delta_rl(args, [model], fresh=True)
    assert all(p.requires_grad == name.endswith(".delta_rl.values") for name, p in model.named_parameters())
    qkv = layer.self_attention.linear_qkv
    rows = qkv.delta_rl.linear_indices.long() // 12
    assert not torch.isin(rows, torch.tensor([8, 9, 10, 11, 24, 25, 26, 27])).any(), "Unselected K projection changed"
    assert (
        layer.mlp.linear_fc1.delta_rl.linear_indices // 12 >= 20
    ).all(), "Gate rows selected despite up-only target"
    original = qkv.weight.clone()
    x = torch.randn(3, 12, requires_grad=True)
    out, _ = qkv(x)
    torch.testing.assert_close(out, F.linear(x, original), rtol=0, atol=0)
    out.sum().backward()
    assert qkv.weight.grad is None
    assert qkv.delta_rl.values.grad is not None
    assert qkv.delta_rl.values.grad.shape == qkv.delta_rl.values.shape
    assert x.grad is not None
    support = qkv.delta_rl.linear_indices.clone()
    finalize_delta_rl(args, [model], fresh=False)
    torch.testing.assert_close(qkv.delta_rl.linear_indices, support, rtol=0, atol=0)


@pytest.mark.parametrize(
    "kind,n_in,n_out",
    [
        ("self_attention.linear_qkv", 12, 32),
        ("self_attention.linear_proj", 16, 12),
        ("mlp.linear_fc1", 12, 40),
        ("mlp.linear_fc2", 20, 12),
    ],
)
def test_merged_gradients_and_snapshot_merge(kind, n_in, n_out):
    torch.manual_seed(123)
    args = args_for(delta_rl_execution="adapter")
    prefix = "module.module.decoder.layers.0." + kind
    specs = projection_specs(args, prefix)
    rows = torch.cat([r for _, r, _ in specs]).sort().values
    assert rows.tolist() == list(range(n_out))
    indices = torch.randperm(n_in * n_out)[:21].sort().values.int()
    adapter = FixedSparseDelta(n_in, n_out, len(indices), dtype=torch.float64, backend="reference", execution="merged")
    adapter.linear_indices.copy_(indices)
    nn.init.normal_(adapter.values, std=0.05)
    adapter.prepare()
    base = torch.randn(n_out, n_in, dtype=torch.float64)
    delta = torch.zeros(n_out * n_in, dtype=torch.float64).scatter(0, indices.long(), adapter.values.detach())
    eff_weight = base + delta.view_as(base)
    x = torch.randn(2, 3, n_in, dtype=torch.float64, requires_grad=True)
    dy = torch.randn(2, 3, n_out, dtype=torch.float64)
    actual = adapter(F.linear(x, eff_weight), x)
    expected = F.linear(x, base + torch.zeros(n_out * n_in, dtype=torch.float64).scatter(0, indices.long(), adapter.values).view_as(base))
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    for a, b in zip(
        torch.autograd.grad(actual, (x, adapter.values), dy),
        torch.autograd.grad(expected, (x, adapter.values), dy),
        strict=True,
    ):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)
    snapshot = {
        prefix + ".delta_rl.values": adapter.values.detach().float().clone(),
        prefix + ".delta_rl.linear_indices": indices.clone(),
    }
    original = base.float().clone()
    merged = merge_delta_rl_weight(args, prefix + ".weight", original, snapshot)
    torch.testing.assert_close(merged, eff_weight.float(), rtol=1e-6, atol=1e-6)
    with torch.no_grad():
        adapter.values.add_(10)
    torch.testing.assert_close(
        merge_delta_rl_weight(args, prefix + ".weight", original, snapshot), merged, rtol=0, atol=0
    )
    torch.testing.assert_close(original, base.float(), rtol=0, atol=0)


def test_fused_norm_hook_uses_normalized_activation():
    adapter = FixedSparseDelta(4, 6, 3, dtype=torch.float64, backend="reference", execution="merged")
    adapter.prepare()
    x = torch.randn(2, 4, dtype=torch.float64)
    normalized = torch.ones(2, 4, dtype=torch.float64)
    base = torch.randn(2, 6, dtype=torch.float64, requires_grad=True)
    module = Namespace(layer_norm_weight=True, te_return_bias=False, delta_rl=adapter)
    actual, bias = _delta_rl_forward_hook(module, (x,), ((base, normalized), None))
    assert bias is None
    actual.sum().backward()
    torch.testing.assert_close(adapter.values.grad, torch.full((3,), 2.0, dtype=torch.float64))


def test_export_rejects_missing_snapshot_state():
    with pytest.raises(KeyError):
        merge_delta_rl_weight(
            args_for(delta_rl_execution="adapter"),
            "module.module.decoder.layers.0.mlp.linear_fc1.weight",
            torch.zeros(40, 12),
            {},
        )


def test_bf16_export_changes_only_selected_coordinates():
    args = args_for(delta_rl_execution="adapter")
    prefix = "module.module.decoder.layers.0.mlp.linear_fc1"
    base = torch.ones(40, 12, dtype=torch.bfloat16)
    indices = torch.tensor([1, 15, 201], dtype=torch.int32)
    values = torch.tensor([0.03125, -0.0625, 0.125], dtype=torch.bfloat16)
    merged = merge_delta_rl_weight(
        args,
        prefix + ".weight",
        base,
        {prefix + ".delta_rl.values": values, prefix + ".delta_rl.linear_indices": indices},
    )
    assert torch.nonzero((merged != base).flatten()).flatten().tolist() == indices.tolist()
    torch.testing.assert_close(merged.flatten()[indices.long()], 1 + values, rtol=0, atol=0)
    assert torch.all(base == 1)


def test_resume_restores_coordinates_values_and_optimizer(tmp_path):
    adapter = FixedSparseDelta(5, 6, 4, dtype=torch.float32, backend="reference", execution="merged")
    adapter.linear_indices.copy_(torch.tensor([1, 9, 14, 28], dtype=torch.int32))
    adapter.prepare()
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=0.01)
    x, y = torch.randn(2, 5), torch.randn(2, 6)
    adapter(y, x).square().sum().backward()
    optimizer.step()
    path = tmp_path / "checkpoint.pt"
    torch.save({"model": adapter.state_dict(), "optimizer": optimizer.state_dict()}, path)
    other = FixedSparseDelta(5, 6, 4, dtype=torch.float32, backend="reference", execution="merged")
    other_opt = torch.optim.AdamW(other.parameters(), lr=0.01)
    state = torch.load(path, weights_only=True)
    other.load_state_dict(state["model"])
    other_opt.load_state_dict(state["optimizer"])
    other.prepare()
    assert set(state["model"]) == {"values", "linear_indices", "base_values"}
    for current, opt in [(adapter, optimizer), (other, other_opt)]:
        opt.zero_grad()
        current(y, x).square().sum().backward()
        opt.step()
    torch.testing.assert_close(other.values, adapter.values, rtol=0, atol=0)
    torch.testing.assert_close(other.linear_indices, adapter.linear_indices, rtol=0, atol=0)


@pytest.mark.parametrize("indices", [[1, 1], [-1, 3], [1, 25], [3, 1]])
def test_reject_invalid_support(indices):
    adapter = FixedSparseDelta(5, 5, 2, backend="reference", execution="merged")
    adapter.linear_indices.copy_(torch.tensor(indices, dtype=torch.int32))
    with pytest.raises(ValueError):
        adapter.prepare()


@pytest.mark.parametrize(
    "overrides",
    [
        {"delta_rl_density": -1},
        {"delta_rl_density": float("nan")},
        {"delta_rl_density": 1},
        {"delta_rl_output_chunk_size": -1, "delta_rl_density": 0},
        {"lora_rank": 16},
        {"tensor_model_parallel_size": 2},
        {"bf16": False},
        {"accumulate_allreduce_grads_in_fp32": False},
        {"async_save": True},
    ],
)
def test_reject_unsupported_configs(overrides):
    with pytest.raises(ValueError):
        validate_delta_rl_args(
            args_for(**(dict(bf16=True, accumulate_allreduce_grads_in_fp32=True, colocate=True) | overrides))
        )


def test_checkpoint_mode_and_metadata(tmp_path):
    base = tmp_path / "base"
    base.mkdir()
    (base / "config.json").write_text('{"model_type":"qwen3"}')
    args = args_for(hf_checkpoint=str(base))
    checkpoint = tmp_path / "iter_0000002"
    checkpoint.mkdir()
    with pytest.raises(ValueError):
        validate_delta_rl_checkpoint(args, checkpoint)

    (checkpoint / "slime_delta_rl.json").write_text(json.dumps(delta_rl_metadata(args)))
    validate_delta_rl_checkpoint(args, checkpoint)
    with pytest.raises(ValueError):
        validate_delta_rl_checkpoint(Namespace(delta_rl_density=0), checkpoint)
    args.delta_rl_density = 0.2
    with pytest.raises(ValueError):
        validate_delta_rl_checkpoint(args, checkpoint)


def test_megatron_layerwise_checkpoint_allows_unequal_k(monkeypatch):
    block_module = pytest.importorskip("megatron.core.transformer.transformer_block")
    from megatron.core.dist_checkpointing.mapping import ShardedTensor

    class Layer(nn.Module):
        def __init__(self, layer_number, count):
            super().__init__()
            self.layer_number = layer_number
            self.values = nn.Parameter(torch.zeros(count))

        def sharded_state_dict(self, prefix, sharded_offsets, metadata):
            key = prefix + "mlp.linear_fc1.delta_rl.values"
            return {key: ShardedTensor.from_rank_offsets(key, self.values, *sharded_offsets)}

    monkeypatch.setattr(block_module, "get_pg_rank", lambda group: 0)
    monkeypatch.setattr(block_module, "get_transformer_layer_offset", lambda *a: 0)
    layers = nn.ModuleList([Layer(1, 7), Layer(2, 8)])
    config = Namespace(
        hetereogenous_dist_checkpoint=True,
        moe_layer_freq=1,
        linear_attention_freq=1,
        heterogeneous_block_specs=False,
        num_layers=2,
    )
    block = SimpleNamespace(
        config=config,
        vp_stage=None,
        pg_collection=Namespace(pp=None),
        tp_group=None,
        layers=layers,
        named_children=lambda: [("layers", layers)],
    )
    state = block_module.TransformerBlock.sharded_state_dict(block, prefix="decoder.", metadata={})
    assert len({tensor.key for tensor in state.values()}) == 2
    assert sorted(tensor.global_shape for tensor in state.values()) == [(7,), (8,)]
    assert all(tensor.prepend_axis_num == 0 for tensor in state.values())


def test_native_optimizer_applies_decay_to_coordinate_vector(monkeypatch):
    optimizer_module = pytest.importorskip("megatron.core.optimizer")
    monkeypatch.setattr(torch.distributed, "get_world_size", lambda: 1)
    monkeypatch.setattr(torch.distributed, "all_gather_object", lambda outputs, obj: outputs.__setitem__(0, obj))
    adapter = FixedSparseDelta(4, 5, 3, backend="reference", execution="merged")
    config = optimizer_module.OptimizerConfig(lr=5e-5, weight_decay=0.1)
    groups = optimizer_module._get_param_groups([adapter], config, config_overrides={})
    assert len(groups) == 1
    assert groups[0]["wd_mult"] == 1
    assert groups[0]["params"] == [adapter.values]
    default = optimizer_module._get_param_groups([adapter], config, config_overrides=None)
    assert default[0]["wd_mult"] == 0, "Regression oracle: Megatron normally excludes 1-D params"

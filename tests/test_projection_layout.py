"""Projection layout contracts shared by the trainer and the SGLang Delta-RL plugin (Qwen3 and Qwen3.5/3.8)."""

import json
from argparse import Namespace

import pytest
import torch
from torch import nn

from slime.backends.megatron_utils.delta_rl import (
    TARGETS,
    FixedSparseDelta,
    _sglang_layout,
    allocate_counts,
    finalize_delta_rl,
    inject_delta_rl,
    projection_specs,
)
from slime.backends.megatron_utils.hf_to_megatron.qwen3_5 import _merge_qkv
from slime.utils import projection_layout as layout
from slime_plugins.sglang_delta_rl import fused_counts

QWEN3_5_TEXT = dict(
    model_type="qwen3_5_text",
    hidden_size=16,
    intermediate_size=24,
    num_attention_heads=4,
    num_key_value_heads=2,
    head_dim=8,
    num_hidden_layers=4,
    attn_output_gate=True,
    linear_num_key_heads=2,
    linear_key_head_dim=4,
    linear_num_value_heads=4,
    linear_value_head_dim=4,
    linear_conv_kernel_dim=4,
    full_attention_interval=4,
    layer_types=["linear_attention"] * 3 + ["full_attention"],
    vocab_size=32,
    rms_norm_eps=1e-6,
)


def qwen3_5_checkpoint(tmp_path):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_5", "text_config": QWEN3_5_TEXT}))
    return str(tmp_path)


def qwen3_5_args(path, **kwargs):
    return Namespace(
        **(
            dict(
                hf_checkpoint=path,
                kv_channels=8,
                hidden_size=16,
                num_attention_heads=4,
                num_query_groups=2,
                ffn_hidden_size=24,
                num_layers=4,
                attention_output_gate=True,
                delta_rl_target_modules=list(TARGETS),
                delta_rl_density=0.05,
                delta_rl_backend="reference",
                delta_rl_execution="adapter",
                delta_rl_selection="random",
                delta_rl_random_seed=0,
            )
            | kwargs
        )
    )


class _Reader:
    def __init__(self, tensors):
        self.tensors = tensors

    def get_tensor(self, name):
        return self.tensors[name]


def test_gated_qkv_rows_follow_the_checkpoint_merge(tmp_path):
    """projection_specs must name, for each HF q/k/v row, the Megatron row the checkpoint loader put it in."""
    cfg = layout.text_config({"text_config": QWEN3_5_TEXT})
    q_rows, kv_rows = 2 * 4 * 8, 2 * 8
    hf = {
        "p.q_proj.weight": torch.arange(q_rows).float()[:, None],
        "p.k_proj.weight": 1000 + torch.arange(kv_rows).float()[:, None],
        "p.v_proj.weight": 2000 + torch.arange(kv_rows).float()[:, None],
    }
    merged = _merge_qkv(_Reader(hf), "p", cfg, "weight")[:, 0]
    specs = projection_specs(qwen3_5_args(qwen3_5_checkpoint(tmp_path)), "decoder.layers.3.self_attention.linear_qkv")
    for target, rows, hf_name in specs:
        assert hf_name == f"model.layers.3.self_attn.{target}"
        torch.testing.assert_close(merged[rows], hf[f"p.{target}.weight"][:, 0], rtol=0, atol=0)


def test_projection_shapes_match_the_hf_model(tmp_path):
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**{k: v for k, v in QWEN3_5_TEXT.items() if k != "model_type"}))
    linears = {
        name: tuple(module.weight.shape)
        for name, module in model.named_modules()
        if isinstance(module, nn.Linear) and name != "lm_head"
    }
    assert layout.projection_shapes({"text_config": QWEN3_5_TEXT}) == linears


def test_deltanet_projections_are_identity_rows_of_plain_linears(tmp_path):
    args = qwen3_5_args(qwen3_5_checkpoint(tmp_path))
    ((target, rows, hf_name),) = projection_specs(args, "decoder.layers.1.self_attention.linear_attn.in_proj_z")
    assert (target, hf_name) == ("in_proj_z", "model.layers.1.linear_attn.in_proj_z")
    torch.testing.assert_close(rows, torch.arange(16))
    assert projection_specs(args, "decoder.layers.1.self_attention.linear_attn.conv1d") == []


def _qwen3_5_megatron_model():
    class TEFakeLinear(nn.Module):
        def __init__(self, n_in, n_out):
            super().__init__()
            self.weight = nn.Parameter(torch.zeros(n_out, n_in))

        def forward(self, x):
            return nn.functional.linear(x, self.weight), None

        def _forward_impl(self, x, weight, *args, **kwargs):
            return nn.functional.linear(x, weight)

    model = nn.Module()
    model.embedding = nn.Embedding(4, 16)
    model.output_layer = TEFakeLinear(16, 4)
    model.decoder = nn.Module()
    layers = []
    for kind in QWEN3_5_TEXT["layer_types"]:
        layer = nn.Module()
        layer.self_attention = nn.Module()
        if kind == "full_attention":
            layer.self_attention.linear_qkv = TEFakeLinear(16, 2 * 32 + 2 * 16)
            layer.self_attention.linear_proj = TEFakeLinear(32, 16)
        else:
            gdn = nn.Module()
            gdn.in_proj_qkv = nn.Linear(16, 2 * 8 + 16, bias=False)
            gdn.in_proj_z = nn.Linear(16, 16, bias=False)
            gdn.in_proj_b = nn.Linear(16, 4, bias=False)
            gdn.in_proj_a = nn.Linear(16, 4, bias=False)
            gdn.out_proj = nn.Linear(16, 16, bias=False)
            layer.self_attention.linear_attn = gdn
        layer.mlp = nn.Module()
        layer.mlp.linear_fc1 = TEFakeLinear(16, 48)
        layer.mlp.linear_fc2 = TEFakeLinear(24, 16)
        layers.append(layer)
    model.decoder.layers = nn.ModuleList(layers)
    return model


@pytest.mark.skipif(not torch.cuda.is_available(), reason="adapter execution runs CUDA kernels")
def test_qwen3_5_injection_and_fused_rollout_layout(tmp_path):
    """Every linear of every layer gets a delta; the SGLang tensors land each value on its own weight, with the
    trainer's and the plugin's per-module counts in agreement."""
    args = qwen3_5_args(qwen3_5_checkpoint(tmp_path))
    model = _qwen3_5_megatron_model().cuda()
    inject_delta_rl(model, args)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(".weight"):
                p.copy_(torch.randn_like(p))
    finalize_delta_rl(args, [model], fresh=True)
    gdn = model.decoder.layers[0].self_attention.linear_attn
    x = torch.randn(3, 16, device="cuda")
    with torch.no_grad():
        gdn.in_proj_b.delta_rl.values.fill_(0.5)
    expected = nn.functional.linear(x, gdn.in_proj_b.weight)
    rows = gdn.in_proj_b.delta_rl.linear_indices.long() // 16
    cols = gdn.in_proj_b.delta_rl.linear_indices.long() % 16
    expected.index_add_(1, rows, 0.5 * x[:, cols])
    torch.testing.assert_close(gdn.in_proj_b(x), expected)

    # Build SGLang's fused weights from the HF projections and check every shipped value against them.
    hf = {}
    for name, module in model.named_modules():
        for target, rows, hf_name in projection_specs(args, name):
            hf[hf_name] = module.weight.detach()[rows]
            with torch.no_grad():  # ship v = W at the selected coordinate
                adapter = module.delta_rl
                adapter.values.copy_(module.weight.detach().reshape(-1)[adapter.linear_indices.long()])
    cfg = layout.load_text_config(args.hf_checkpoint)
    fused_weights = {}
    for layer in range(4):
        groups = {}
        for hf_name in layout.projection_shapes(cfg, layout.TARGETS, {layer}):
            target = hf_name.rsplit(".", 1)[1]
            module, shard = layout.sglang_fused(cfg, target)
            groups.setdefault(module, {})[shard] = hf[hf_name]
        for module, shards in groups.items():
            fused_weights[f"model.layers.{layer}.{module}"] = torch.cat([shards[s] for s in sorted(shards)])
    shipped = {}
    for name, module in model.named_modules():
        adapter = getattr(module, "delta_rl", None)
        if isinstance(adapter, FixedSparseDelta):
            fused, indices, order = _sglang_layout(args, name, adapter)
            shipped.setdefault(fused, []).append((indices.long(), adapter.values.detach()[order]))
    counts = fused_counts({"text_config": QWEN3_5_TEXT}, args.delta_rl_density, list(TARGETS))
    assert {name: sum(i.numel() for i, _ in pieces) for name, pieces in shipped.items()} == counts
    for fused, pieces in shipped.items():
        weight = fused_weights[fused].reshape(-1)
        for indices, values in pieces:
            torch.testing.assert_close(weight[indices], values, rtol=0, atol=0)
    assert "model.layers.0.linear_attn.in_proj_qkvz" in shipped and "model.layers.3.qkv_proj" in shipped


def test_qwen3_allocation_is_unchanged():
    """The generic layout reproduces the Qwen3 (4B) allocation the earlier experiments used."""
    config = dict(
        model_type="qwen3",
        hidden_size=2560,
        intermediate_size=9728,
        num_attention_heads=32,
        num_key_value_heads=8,
        head_dim=128,
        num_hidden_layers=36,
    )
    q, kv, hidden, ffn = 32 * 128, 8 * 128, 2560, 9728
    old_shapes = dict(
        q_proj=(q, hidden),
        k_proj=(kv, hidden),
        v_proj=(kv, hidden),
        o_proj=(hidden, q),
        gate_proj=(ffn, hidden),
        up_proj=(ffn, hidden),
        down_proj=(hidden, ffn),
    )
    old = {
        f"model.layers.{layer}.{'self_attn' if t in TARGETS[:4] else 'mlp'}.{t}": old_shapes[t][0] * old_shapes[t][1]
        for layer in range(36)
        for t in old_shapes
    }
    new = {name: out * n_in for name, (out, n_in) in layout.projection_shapes(config).items()}
    assert new == old
    assert allocate_counts(new, 0.0005) == allocate_counts(old, 0.0005)
    assert sum(fused_counts(config, 0.0005, list(TARGETS)).values()) == 1_816_657


@pytest.mark.parametrize("target", ["q_proj", "up_proj"])
def test_partial_targets_keep_fused_offsets(target):
    """An untargeted projection still occupies its rows of the fused SGLang module."""
    args = Namespace(
        kv_channels=4,
        hidden_size=16,
        num_attention_heads=4,
        num_query_groups=2,
        ffn_hidden_size=12,
        num_layers=1,
        delta_rl_target_modules=[target],
    )
    name = "decoder.layers.0.self_attention.linear_qkv" if target == "q_proj" else "decoder.layers.0.mlp.linear_fc1"
    n_out = 32 if target == "q_proj" else 24
    adapter = FixedSparseDelta(16, n_out, 3, execution="adapter")
    ((_, rows, _),) = projection_specs(args, name)
    picked = rows[torch.tensor([0, 3, 5])] * 16 + torch.tensor([1, 2, 3])
    adapter.linear_indices.copy_(picked.sort().values.int())
    fused, indices, _ = _sglang_layout(args, name, adapter)
    fused_rows = (indices.long() // 16).tolist()
    expected_first = 0 if target == "q_proj" else 12  # up_proj sits after the 12 gate rows
    assert min(fused_rows) >= expected_first


@pytest.mark.skipif(not torch.cuda.is_available(), reason="rollout tensors are built on the current CUDA device")
def test_qwen3_5_lora_plugin_matches_the_trainer(tmp_path):
    """The SGLang plugin's fused y + B (A x) equals the trainer's per-projection LoRA outputs, in HF row order."""
    from types import SimpleNamespace

    from slime.backends.megatron_utils.lora import inject_lora, lora_rollout_tensors
    from slime_plugins import sglang_lora

    torch.backends.cuda.matmul.allow_tf32 = False  # exact FP32 GEMMs on both sides
    path = qwen3_5_checkpoint(tmp_path)
    cfg = layout.load_text_config(path)
    shapes = layout.projection_shapes(cfg)
    args = qwen3_5_args(
        path,
        lora_rank=1,
        lora_alpha=None,
        lora_target_modules=list(TARGETS),
        lora_resolved_ranks={name: 1 for name in shapes},
        bf16=False,
    )
    model = _qwen3_5_megatron_model().cuda()
    inject_lora(model, args)
    torch.manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(torch.randn_like(p))
    # Reference: every HF projection = its Megatron rows of (W x + LoRA x), via the trainer's own forward.
    xs = {n: torch.randn(5, n, device="cuda") for n in (16, 24, 32)}
    hf_out = {}
    for name, module in model.named_modules():
        rows_of = projection_specs(Namespace(**{**vars(args), "delta_rl_target_modules": list(TARGETS)}), name)
        if not rows_of:
            continue
        out = module(xs[module.weight.shape[1]])
        out = out if isinstance(out, torch.Tensor) else out[0]
        for target, rows, hf_name in rows_of:
            hf_out[hf_name] = out[:, rows.cuda()]
        for target, rows, hf_name in rows_of:
            hf_out[hf_name + ".base_weight"] = module.weight.detach()[rows.cuda()]
    # SGLang side: fused base modules built from the HF projections, then the plugin.
    sglang = nn.Module()
    sglang.model = nn.Module()
    sglang.model.layers = nn.ModuleList([nn.Module() for _ in range(4)])

    class FusedLinear(nn.Module):
        def __init__(self, weight):
            super().__init__()
            self.weight = nn.Parameter(weight, requires_grad=False)
            self.output_size, self.input_size = weight.shape

        def forward(self, x):
            return nn.functional.linear(x, self.weight), None

    fused_members = {}
    for hf_name in shapes:
        layer, target = int(hf_name.split(".")[2]), hf_name.rsplit(".", 1)[1]
        module, shard = layout.sglang_fused(cfg, target)
        fused_members.setdefault((layer, module), {})[shard] = hf_name
    for (layer, module), members in fused_members.items():
        weight = torch.cat([hf_out[members[s] + ".base_weight"] for s in sorted(members)])
        parent = sglang.model.layers[layer]
        *path_parts, leaf = module.split(".")
        for part in path_parts:
            if not hasattr(parent, part):
                parent.add_module(part, nn.Module())
            parent = getattr(parent, part)
        parent.add_module(leaf, FusedLinear(weight))
    os_env = {"SLIME_LORA_RANKS": json.dumps(args.lora_resolved_ranks)}
    import os

    os.environ.update(os_env)
    sglang.load_weights = lambda weights, *a, **k: None
    sglang_lora.install(
        sglang, SimpleNamespace(hf_config={"text_config": QWEN3_5_TEXT}, dtype=torch.float32), SimpleNamespace(tp_size=1)
    )
    sglang.load_weights(lora_rollout_tensors(args, [model]))
    for (layer, module), members in fused_members.items():
        fused = sglang.model.layers[layer].get_submodule(module)
        out, _ = fused(xs[fused.input_size])
        expected = torch.cat([hf_out[members[s]] for s in sorted(members)], dim=1)
        # The shipped A / B are rounded to FP16 (args.bf16 is False); a layout error would be O(10).
        torch.testing.assert_close(out, expected, rtol=2e-3, atol=5e-2)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="sketches live on CUDA")
def test_qwen3_5_logra_sketches_every_linear(tmp_path):
    """LoGRA sketches all Qwen3.5 linears; on a DeltaNet plain linear S = G^T (X A^T)."""
    from slime.backends.megatron_utils.logra import inject_logra, layer_seed, make_projection

    args = qwen3_5_args(qwen3_5_checkpoint(tmp_path), logra_rank=2, logra_kl_control="fd")
    model = _qwen3_5_megatron_model().cuda()
    inject_logra(model, args)
    sketched = {m.name for _, module in model.named_modules() for m in getattr(module, "logra", [])}
    assert sketched == set(layout.projection_shapes({"text_config": QWEN3_5_TEXT}))
    linear = model.decoder.layers[0].self_attention.linear_attn.in_proj_qkv
    (m,) = linear.logra
    m.set_projection(make_projection(2, 16, layer_seed(0, 0, m.name)))
    x = torch.randn(7, 16, device="cuda", requires_grad=True)
    g = torch.randn(7, 32, device="cuda")
    y = linear(x)
    torch.testing.assert_close(y, nn.functional.linear(x, linear.weight))
    y.backward(g)
    expected = g.T @ (x.detach() @ m.A_host.to("cuda").T)
    torch.testing.assert_close(m.S, expected, rtol=1e-4, atol=1e-4)
    with pytest.raises(ValueError):
        inject_logra(_qwen3_5_megatron_model().cuda(), qwen3_5_args(args.hf_checkpoint, logra_rank=2, logra_kl_control="jvp"))

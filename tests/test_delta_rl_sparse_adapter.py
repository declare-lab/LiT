"""Unmerged (adapter) Delta-RL branch: sparse FP32 CSR kernel shared by the trainer and the SGLang plugin."""

import pytest
import torch

from slime.utils.delta_rl import grouped_metadata, sparse_delta_add_fp32
from slime.utils.delta_rl_kernels import csr_add_fp32_

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@pytest.fixture(autouse=True)
def _exact_fp32(monkeypatch):
    monkeypatch.setattr(torch.backends.cuda.matmul, "allow_tf32", False)


def _case(tokens, n_out, n_in, count, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    indices = torch.randperm(n_out * n_in, device="cuda", generator=g)[:count].sort().values.int()
    values = torch.randn(count, device="cuda", generator=g) * 1e-2
    x = torch.randn(tokens, n_in, device="cuda", generator=g).bfloat16()
    base = torch.randn(tokens, n_out, device="cuda", generator=g).bfloat16()
    dense = torch.zeros(n_out * n_in, device="cuda")
    dense[indices.long()] = values
    return indices, values, x, base, dense.view(n_out, n_in)


def _metadata(indices, n_out, n_in):
    row_ptr, csc_order, col_ptr = grouped_metadata(indices, n_out, n_in)
    cols = (indices.long() % n_in).int()
    csc_rows = (indices.long() // n_in)[csc_order.long()].int()
    return row_ptr, cols, csc_order, col_ptr, csc_rows


@pytest.mark.parametrize("tokens", [5, 64, 300])
def test_forward_is_base_plus_fp32_delta_rounded_once(tokens):
    n_out, n_in = 384, 256
    indices, values, x, base, dense = _case(tokens, n_out, n_in, 600)
    row_ptr, cols, *_ = _metadata(indices, n_out, n_in)
    out = csr_add_fp32_(base.clone(), x, values, cols, row_ptr)
    expected = (base.float() + x.float() @ dense.t()).bfloat16()
    # Same FP32 sum up to summation order, then one rounding: at most one bf16 ulp apart, almost always equal.
    assert (out.float() - expected.float()).abs().max() <= expected.float().abs().max() * 2**-7
    assert (out != expected).float().mean() < 1e-3


def test_trainer_branch_matches_rollout_kernel_bitwise():
    """The trainer reads a feature-major copy of x, SGLang the row-major x: same values, same sums."""
    n_out, n_in = 512, 320
    indices, values, x, base, _ = _case(700, n_out, n_in, 900, seed=1)
    meta = _metadata(indices, n_out, n_in)
    trainer = sparse_delta_add_fp32(base, x, values, indices, *meta)
    rollout = csr_add_fp32_(base.clone(), x, values, meta[1], meta[0])
    assert torch.equal(trainer, rollout)


def test_backward_matches_dense_reference():
    n_out, n_in, tokens = 256, 192, 333
    indices, values, x, base, dense = _case(tokens, n_out, n_in, 500, seed=2)
    meta = _metadata(indices, n_out, n_in)
    x = x.requires_grad_(True)
    v = values.clone().requires_grad_(True)
    up = torch.randn(tokens, n_out, device="cuda").bfloat16()
    (sparse_delta_add_fp32(base, x, v, indices, *meta).float() * up.float()).sum().backward()
    rows, cols = indices.long() // n_in, indices.long() % n_in
    dv_ref = (x.detach().float()[:, cols] * up.float()[:, rows]).sum(0)
    torch.testing.assert_close(v.grad, dv_ref, rtol=1e-4, atol=1e-4)
    dx_ref = up.float() @ dense
    torch.testing.assert_close(x.grad.float(), dx_ref, rtol=2e-2, atol=2e-3)
    assert v.grad.dtype == torch.float32


def test_adapter_values_stay_fp32_through_bf16_cast():
    from slime.backends.megatron_utils.delta_rl import FixedSparseDelta

    module = FixedSparseDelta(8, 4, 3, device="cuda", dtype=torch.bfloat16, execution="adapter")
    module.bfloat16()
    assert module.values.dtype == torch.float32
    merged = FixedSparseDelta(8, 4, 3, device="cuda", dtype=torch.bfloat16, execution="merged").bfloat16()
    assert merged.values.dtype == torch.bfloat16


def test_sglang_layout_maps_megatron_coordinates_into_fused_rows():
    """Every selected Megatron coordinate lands on the same weight in SGLang's [q; k; v] / [gate; up] layout."""
    from types import SimpleNamespace

    from slime.backends.megatron_utils.delta_rl import TARGETS, FixedSparseDelta, _sglang_layout, projection_specs

    args = SimpleNamespace(
        kv_channels=4,
        hidden_size=16,
        num_attention_heads=4,
        num_query_groups=2,
        ffn_hidden_size=12,
        delta_rl_target_modules=list(TARGETS),
    )
    for kind, n_out, n_in, section in (
        ("linear_qkv", 32, 16, "self_attention"),
        ("linear_fc1", 24, 16, "mlp"),
        ("linear_proj", 16, 16, "self_attention"),
        ("linear_fc2", 16, 12, "mlp"),
    ):
        name = f"decoder.layers.3.{section}.{kind}"
        weight = torch.randn(n_out, n_in, device="cuda")
        adapter = FixedSparseDelta(n_in, n_out, 40, device="cuda", execution="adapter")
        adapter.linear_indices.copy_(torch.randperm(n_out * n_in, device="cuda")[:40].sort().values.int())
        adapter.values.data.copy_(weight.view(-1)[adapter.linear_indices.long()])
        fused_name, fused_indices, order = _sglang_layout(args, name, adapter)
        specs = sorted(projection_specs(args, name), key=lambda spec: spec[2])
        hf = {hf_name.rsplit(".", 1)[1]: weight[rows.cuda()] for _, rows, hf_name in specs}
        stack = {
            "linear_qkv": ["q_proj", "k_proj", "v_proj"],
            "linear_fc1": ["gate_proj", "up_proj"],
            "linear_proj": ["o_proj"],
            "linear_fc2": ["down_proj"],
        }[kind]
        fused = torch.cat([hf[t] for t in stack])
        assert fused_name.startswith("model.layers.3.")
        assert torch.all(fused_indices[1:] > fused_indices[:-1])
        torch.testing.assert_close(fused.view(-1)[fused_indices.long()], adapter.values.data[order], rtol=0, atol=0)


def test_fp8_base_matches_rollout_checkpoint_bitwise():
    """Trainer-side FP8 base uses the converter's arithmetic: same bytes and scales as the served checkpoint."""
    from pathlib import Path

    from safetensors import safe_open

    from slime.backends.megatron_utils.delta_rl import block_fp8

    root = Path(__file__).resolve().parents[1] / "model"
    if not (root / "Qwen3-4B-Base-FP8").is_dir():
        pytest.skip("needs model/Qwen3-4B-Base and its FP8 export")

    def tensor(directory, name):
        for shard in sorted((root / directory).glob("*.safetensors")):
            with safe_open(shard, "pt", device="cuda") as f:
                if name in f.keys():
                    return f.get_tensor(name)
        raise KeyError(name)

    name = "model.layers.0.mlp.gate_proj.weight"
    data, scale = block_fp8(tensor("Qwen3-4B-Base", name))
    assert torch.equal(data.view(torch.uint8), tensor("Qwen3-4B-Base-FP8", name).view(torch.uint8))
    assert torch.equal(scale, tensor("Qwen3-4B-Base-FP8", name + "_scale_inv"))


def test_fp8_base_linear_matches_dequantized_reference_and_frees_transpose():
    te = pytest.importorskip("transformer_engine.pytorch")
    from transformer_engine.common.recipe import Float8BlockScaling

    from slime.backends.megatron_utils.delta_rl import _store_base_fp8, block_fp8

    if torch.cuda.get_device_capability() < (9, 0):
        pytest.skip("FP8 blockwise GEMMs need sm90")
    n_out, n_in, tokens = 1024, 512, 256
    linear = te.Linear(n_in, n_out, bias=False, params_dtype=torch.bfloat16, device="cuda")
    linear.requires_grad_(False)
    w = linear.weight.detach().clone()
    _store_base_fp8(linear)
    assert linear.weight._columnwise_data is None
    data, scale = block_fp8(w)
    deq = (data.float().view(8, 128, 4, 128) * scale.view(8, 1, 4, 1)).view(n_out, n_in)
    torch.testing.assert_close(linear.weight.dequantize(dtype=torch.float32), deq, rtol=0, atol=0)
    x = torch.randn(tokens, n_in, device="cuda").bfloat16().requires_grad_(True)
    up = torch.randn(tokens, n_out, device="cuda").bfloat16()
    with te.fp8_autocast(enabled=True, fp8_recipe=Float8BlockScaling()):
        y = linear(x)
    (y.float() * up.float()).sum().backward()
    assert linear.weight._columnwise_data is None
    # Activations and dY are still FP8-quantized per 1x128 block, so compare loosely against the exact product.
    ref_y = x.detach().float() @ deq.t()
    assert (y.float() - ref_y).norm() / ref_y.norm() < 0.08
    ref_dx = up.float() @ deq
    assert (x.grad.float() - ref_dx).norm() / ref_dx.norm() < 0.08


@pytest.mark.parametrize("temperature", [1.0, 0.7])
def test_chunked_output_logprobs_match_full_logits(temperature):
    """--delta-rl-output-chunk-size: same log-probs, entropy and d hidden as the full [N, V] logits path."""
    from slime.utils.selected_log_probs import selected_log_probs, selected_log_probs_from_hidden

    n, h, v, k = 2500, 256, 50021, 9
    g = torch.Generator(device="cuda").manual_seed(3)
    hidden = torch.randn(n, h, device="cuda", generator=g).bfloat16().float()
    weight = (torch.randn(v, h, device="cuda", generator=g) * 0.05).bfloat16()
    ids = torch.randint(0, v, (n, k), device="cuda", generator=g)
    ids[:100] = -1  # prompt rows carry sentinel ids
    ids[200:300, 1] = ids[200:300, 0]  # sampled token repeated in the head: gradients must add
    up = torch.randn(n, k, device="cuda", generator=g)

    ref_hidden = hidden.clone().requires_grad_(True)
    logits = torch.nn.functional.linear(ref_hidden.to(weight.dtype), weight).float()
    ref_out, ref_entropy = selected_log_probs(logits, ids, temperature)
    (ref_out * up).sum().backward()

    chunk_hidden = hidden.clone().requires_grad_(True)
    out, entropy = selected_log_probs_from_hidden(chunk_hidden, weight, ids, temperature, chunk=1024)
    (out * up).sum().backward()

    torch.testing.assert_close(out, ref_out, rtol=0, atol=1e-5)
    torch.testing.assert_close(entropy, ref_entropy, rtol=0, atol=1e-5)
    # d hidden comes from a BF16 dgrad GEMM over V; cuBLAS reduces a 1024-row GEMM in another order than the full
    # one, so outputs differ by BF16 output rounding (<= 1 ulp). Per chunk the result is bit-identical.
    diff = chunk_hidden.grad - ref_hidden.grad
    assert diff.norm() / ref_hidden.grad.norm() < 2**-8
    per_chunk = []
    for start in range(0, n, 1024):
        rows = hidden[start : start + 1024].clone().requires_grad_(True)
        logits = torch.nn.functional.linear(rows.to(weight.dtype), weight).float()
        (
            selected_log_probs(logits, ids[start : start + 1024], temperature)[0] * up[start : start + 1024]
        ).sum().backward()
        per_chunk.append(rows.grad)
    assert torch.equal(chunk_hidden.grad, torch.cat(per_chunk))
    assert chunk_hidden.grad.dtype == hidden.dtype
    assert (out[:100] == 0).all() and (chunk_hidden.grad[:100] == 0).all()


def test_chunked_output_logprobs_reject_trainable_weight():
    from slime.utils.selected_log_probs import selected_log_probs_from_hidden

    hidden = torch.randn(4, 8, device="cuda")
    weight = torch.randn(16, 8, device="cuda", requires_grad=True)
    with pytest.raises(ValueError, match="frozen output weight"):
        selected_log_probs_from_hidden(hidden, weight, torch.zeros(4, 1, dtype=torch.long, device="cuda"))


def test_fp8_base_w8a16_without_fp8_autocast():
    """Without --fp8-format (e.g. sm89) TE dequantizes the FP8 base and runs a BF16 GEMM; no transpose is kept."""
    te = pytest.importorskip("transformer_engine.pytorch")

    from slime.backends.megatron_utils.delta_rl import _store_base_fp8, block_fp8

    linear = te.Linear(512, 1024, bias=False, params_dtype=torch.bfloat16, device="cuda")
    linear.requires_grad_(False)
    data, scale = block_fp8(linear.weight.detach().clone())
    _store_base_fp8(linear)
    deq = (data.float().view(8, 128, 4, 128) * scale.view(8, 1, 4, 1)).view(1024, 512).bfloat16().float()
    x = torch.randn(300, 512, device="cuda").bfloat16().requires_grad_(True)
    up = torch.randn(300, 1024, device="cuda").bfloat16()
    y = linear(x)
    (y.float() * up.float()).sum().backward()
    ref = x.detach().float() @ deq.t()
    assert (y.float() - ref).norm() / ref.norm() < 2**-8
    ref_dx = up.float() @ deq
    assert (x.grad.float() - ref_dx).norm() / ref_dx.norm() < 2**-8
    assert linear.weight._columnwise_data is None


@pytest.mark.parametrize("layers", [None, "10-23", "0-23,32-35"])
@pytest.mark.parametrize("targets", [None, ["gate_proj", "up_proj", "down_proj"]])
def test_layer_subset_allocation_matches_sglang_plugin(layers, targets):
    """--delta-rl-layers: trainer and SGLang plugin allocate identical coordinate counts per fused projection."""
    from types import SimpleNamespace

    from slime.backends.megatron_utils.delta_rl import (
        TARGETS,
        _parse_layer_ranges,
        allocate_counts,
        projection_specs,
        selected_layers,
    )
    from slime_plugins.sglang_delta_rl import fused_counts

    targets = targets or list(TARGETS)
    args = SimpleNamespace(
        kv_channels=128,
        hidden_size=2560,
        num_attention_heads=32,
        num_query_groups=8,
        ffn_hidden_size=9728,
        num_layers=36,
        delta_rl_target_modules=targets,
        delta_rl_layers=layers,
    )
    n_in = {"linear_qkv": 2560, "linear_proj": 4096, "linear_fc1": 2560, "linear_fc2": 9728}
    section = {
        "linear_qkv": "self_attention",
        "linear_proj": "self_attention",
        "linear_fc1": "mlp",
        "linear_fc2": "mlp",
    }
    sizes = {}
    for layer in sorted(selected_layers(args)):
        for kind in n_in:
            for _, rows, hf_name in projection_specs(args, f"decoder.layers.{layer}.{section[kind]}.{kind}"):
                sizes[hf_name] = rows.numel() * n_in[kind]
    trainer = allocate_counts(sizes, 0.0005)
    config = SimpleNamespace(
        head_dim=128,
        hidden_size=2560,
        num_attention_heads=32,
        num_key_value_heads=8,
        intermediate_size=9728,
        num_hidden_layers=36,
    )
    rollout = fused_counts(config, 0.0005, targets, _parse_layer_ranges(layers or ""))
    fused = {"q_proj": "self_attn.qkv_proj", "k_proj": "self_attn.qkv_proj", "v_proj": "self_attn.qkv_proj"}
    fused |= {"o_proj": "self_attn.o_proj", "gate_proj": "mlp.gate_up_proj", "up_proj": "mlp.gate_up_proj"}
    fused |= {"down_proj": "mlp.down_proj"}
    expected = {}
    for name, count in trainer.items():
        key = f"{name.rsplit('.', 2)[0]}.{fused[name.rsplit('.', 1)[1]]}"
        expected[key] = expected.get(key, 0) + count
    assert rollout == expected
    assert {int(k.split(".")[2]) for k in rollout} == selected_layers(args)

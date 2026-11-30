"""Merged Delta-RL execution: train on bf16(W0 + scatter(v)), the exact rollout weight."""

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from slime.backends.megatron_utils.delta_rl import (
    FixedSparseDelta,
    merge_delta_rl_weight,
    merged_selected_values,
    sync_merged_delta_rl_weights,
)
from slime.utils.delta_rl import selected_weight_grad


def _check_dv(device, backend, dtype):
    torch.manual_seed(0)
    n_out, n_in, tokens = 24, 40, 33
    weight = torch.randn(n_out, n_in, device=device, dtype=dtype)
    indices = torch.randperm(n_out * n_in, device=device)[:50].sort().values.int()
    values = torch.zeros(50, device=device, dtype=dtype, requires_grad=True)
    x = torch.randn(tokens, n_in, device=device, dtype=dtype, requires_grad=True)
    out = selected_weight_grad(x @ weight.t(), x, values, indices, backend)
    grad = torch.randn_like(out)
    out.backward(grad)
    reference = (grad.float().t() @ x.detach().float()).reshape(-1)[indices.long()]
    torch.testing.assert_close(
        values.grad.float(),
        reference,
        rtol=2e-2 if dtype == torch.bfloat16 else 1e-5,
        atol=1e-2 if dtype == torch.bfloat16 else 1e-5,
    )
    # dX comes only from the merged GEMM, never from the sparse branch.
    torch.testing.assert_close(x.grad.float(), (grad @ weight).float(), rtol=1e-2, atol=1e-2)


def test_selected_weight_grad_reference():
    _check_dv("cpu", "reference", torch.float32)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
def test_selected_weight_grad_compact_h2():
    _check_dv("cuda", "compact-h2", torch.bfloat16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
def test_selected_weight_grad_dense_gather():
    _check_dv("cuda", "dense-gather", torch.bfloat16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
def test_dense_gather_matches_compact_h2_across_chunks(monkeypatch):
    import slime.utils.delta_rl as delta_rl
    from slime.utils.delta_rl_kernels import _launch_sddmm_grad_values, feature_major_copy

    torch.manual_seed(2)
    n_out, n_in, tokens, count = 300, 192, 257, 900
    x = torch.randn(tokens, n_in, device="cuda", dtype=torch.bfloat16)
    dy = torch.randn(tokens, n_out, device="cuda", dtype=torch.bfloat16)
    indices = torch.randperm(n_out * n_in, device="cuda")[:count].sort().values.int()
    monkeypatch.setattr(delta_rl, "_DENSE_GATHER_CHUNK_ELEMENTS", 7 * n_in)  # several uneven row chunks
    dense = delta_rl.dense_gather_grad_values(x, dy, indices, torch.empty(count, device="cuda", dtype=torch.float32))
    rows, cols = indices.long() // n_in, indices.long() % n_in
    exact = (dy.double()[:, rows] * x.double()[:, cols]).sum(0)
    sddmm = torch.empty(count, device="cuda", dtype=torch.float32)
    _launch_sddmm_grad_values(
        feature_major_copy(x), feature_major_copy(dy), indices, sddmm, in_features=n_in, block_k=16, block_t=128
    )
    # Both accumulate BF16 products in FP32; only the summation order differs.
    assert (dense.double() - exact).abs().max() <= 1e-4 * exact.abs().max()
    assert (sddmm.double() - exact).abs().max() <= 1e-4 * exact.abs().max()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA kernels")
def test_compact_h2_no_grad_forward_is_identity():
    # The no-grad first pass of activation recompute skips the feature-major copy; output is untouched.
    x = torch.randn(9, 40, device="cuda", dtype=torch.bfloat16)
    base = torch.randn(9, 24, device="cuda", dtype=torch.bfloat16)
    values = torch.zeros(50, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    indices = torch.randperm(24 * 40, device="cuda")[:50].sort().values.int()
    with torch.no_grad():
        out = selected_weight_grad(base, x, values, indices, "compact-h2")
    assert torch.equal(out, base)


class Owner(nn.Module):
    def __init__(self, weight, adapter):
        super().__init__()
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.delta_rl = adapter


def make_owner():
    torch.manual_seed(1)
    base = (torch.randn(4, 4) * 0.05).to(torch.bfloat16)
    adapter = FixedSparseDelta(4, 4, 4, dtype=torch.bfloat16, backend="reference", execution="merged")
    adapter.linear_indices.copy_(torch.tensor([0, 1, 8, 9], dtype=torch.int32))
    adapter.selection_specs = [(torch.tensor([0, 1]), 2), (torch.tensor([2, 3]), 2)]
    adapter.prepare()
    adapter.base_values.copy_(base.view(-1)[adapter.linear_indices.long()])
    return Owner(base.clone(), adapter), base


def test_sync_writes_bf16_merge_and_export_is_unchanged():
    owner, base = make_owner()
    args = SimpleNamespace(delta_rl_density=0.5, delta_rl_execution="merged", delta_rl_target_modules=["o_proj"])
    with torch.no_grad():
        owner.delta_rl.values.copy_(torch.tensor([1e-3, -2e-3, 5e-4, 0.0]))
    sync_merged_delta_rl_weights(args, [owner])
    index = owner.delta_rl.linear_indices.long()
    expected = (base.view(-1)[index].float() + owner.delta_rl.values.float()).to(torch.bfloat16)
    assert torch.equal(owner.weight.view(-1)[index], expected)
    assert torch.equal(merged_selected_values(owner.delta_rl), expected)
    untouched = torch.ones(16, dtype=torch.bool)
    untouched[index] = False
    assert torch.equal(owner.weight.view(-1)[untouched], base.view(-1)[untouched])
    # Rollout export must send the training weight bit-for-bit, not merge a second time.
    assert (
        merge_delta_rl_weight(args, "decoder.layers.0.self_attention.linear_proj.weight", owner.weight, {})
        is owner.weight
    )

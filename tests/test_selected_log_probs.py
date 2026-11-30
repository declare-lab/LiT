import pytest
import torch

from slime.utils.selected_log_probs import selected_log_probs


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("temperature", [0.8, 1.0, 1.7])
@pytest.mark.parametrize("vocab", [37, 4097, 151936])
def test_selected_values_entropy_and_duplicate_id_gradients(device, temperature, vocab):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(9)
    # Non-contiguous row stride; BF16-produced logits cast to FP32 like training.
    z = (torch.randn(14, vocab, device=device, dtype=torch.bfloat16).float()[::2] + 80).requires_grad_()
    ids = torch.randint(vocab, (7, 9), device=device)
    ids[:, 1] = ids[:, 0]  # sampled action also in SC head
    ids[0, :] = -1  # prompt / padding has no loss gradient
    ids[2, 3] = -1
    weight = torch.randn(7, 9, device=device)
    actual, entropy = selected_log_probs(z, ids, temperature)
    logp = (z / temperature).log_softmax(-1)
    ref = logp.gather(-1, ids.clamp_min(0)).masked_fill(ids < 0, 0.0)
    ref_entropy = -(logp.exp() * logp).sum(-1)
    torch.testing.assert_close(actual, ref, atol=4e-5, rtol=5e-6)
    torch.testing.assert_close(entropy, ref_entropy, atol=4e-5, rtol=5e-6)
    ga = torch.autograd.grad((actual * weight).sum(), z)[0]
    gr = torch.autograd.grad((ref * weight).sum(), z)[0]
    torch.testing.assert_close(ga, gr, atol=3e-6, rtol=2e-5)
    assert ga[0].count_nonzero() == 0
    assert not entropy.requires_grad


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_empty_rows(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    z = torch.empty(0, 32, device=device, requires_grad=True)
    values, entropy = selected_log_probs(z, torch.empty(0, 4, device=device, dtype=torch.long))
    values.sum().backward()
    assert z.grad.shape == z.shape and entropy.numel() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("gap", [0.0, 8.0, 16.0, 40.0])
def test_sc_peaked_distribution_tail_floor(gap):
    from slime.utils.ppo_utils import calculate_topk_log_probs
    from slime.utils.score_centering import score_centering_correction

    torch.manual_seed(31)
    z = torch.randn(8, 151936, device="cuda")
    z[:, :128] += gap
    z.requires_grad_()
    ids = torch.arange(128, device="cuda").expand(8, -1)
    q = (z.detach() + 0.1 * torch.randn_like(z)).log_softmax(-1)[:, :128]
    old = calculate_topk_log_probs(z, ids, None)
    new, _ = selected_log_probs(z, ids)
    a = score_centering_correction(old, q)[0].sum()
    b = score_centering_correction(new, q)[0].sum()
    ga = torch.autograd.grad(a, z)[0]
    gb = torch.autograd.grad(b, z)[0]
    # Absolute checks remain meaningful for near-zero centering corrections.
    torch.testing.assert_close(ga, gb, atol=3e-6, rtol=2e-4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA unavailable")
@pytest.mark.parametrize("mode", ["none", "tis", "mis"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_joint_policy_cuda_matches_legacy(mode, dtype, monkeypatch):
    from megatron.core import mpu
    from test_score_centering import args, make_batch

    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean
    from slime.backends.megatron_utils.loss import policy_loss_function

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: 1, raising=False)
    batch = make_batch()
    for key, values in batch.items():
        if isinstance(values, list):
            batch[key] = [v.cuda() if isinstance(v, torch.Tensor) else v for v in values]
    z = torch.randn(1, 16, 12, device="cuda", dtype=dtype).requires_grad_()
    a = args(mode=mode)
    reduce = get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], batch["rollout_mask_sums"]
    )
    results = []
    for flag in ["0", "1"]:
        monkeypatch.setenv("SLIME_FUSED_SC", flag)
        loss, metrics = policy_loss_function(a, batch, z.float(), reduce)
        results.append((loss, metrics, torch.autograd.grad(loss, z)[0]))
    torch.testing.assert_close(results[0][0], results[1][0], atol=3e-6, rtol=3e-6)
    for key in results[0][1]:
        torch.testing.assert_close(results[0][1][key], results[1][1][key], atol=3e-6, rtol=3e-6)
    tol = 0.008 if dtype == torch.bfloat16 else 3e-6
    torch.testing.assert_close(results[0][2], results[1][2], atol=tol, rtol=tol)

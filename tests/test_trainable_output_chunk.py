import pytest
import torch

from slime.utils.selected_log_probs import selected_log_probs, selected_log_probs_from_hidden


pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


@pytest.mark.parametrize("chunk", [7, 64, 128])
@pytest.mark.parametrize("trainable", [False, True])
@pytest.mark.parametrize("temperature", [0.8, 1.7])
def test_chunked_output_matches_dense_autograd(chunk, trainable, temperature):
    torch.manual_seed(123)
    h = (torch.randn(65, 64, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_()
    w = (torch.randn(257, 64, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_(trainable)
    ids = torch.randint(257, (65, 9), device="cuda")
    ids[:, 1] = ids[:, 0]
    ids[0] = -1
    g = torch.randn(65, 9, device="cuda")
    z = torch.nn.functional.linear(h, w).float()
    lp = (z / temperature).log_softmax(-1)
    ref = lp.gather(-1, ids.clamp_min(0)).masked_fill(ids < 0, 0)
    ref_entropy = -(lp.exp() * lp).sum(-1)
    actual, entropy = selected_log_probs_from_hidden(h.float(), w, ids, temperature, chunk)
    torch.testing.assert_close(actual, ref, atol=4e-5, rtol=1e-5)
    torch.testing.assert_close(entropy, ref_entropy, atol=4e-5, rtol=1e-5)
    inputs = (h, w) if trainable else (h,)
    ga = torch.autograd.grad((actual * g).sum(), inputs)
    gr = torch.autograd.grad((ref * g).sum(), inputs)
    for a, r in zip(ga, gr, strict=True):
        torch.testing.assert_close(a, r, atol=0.008, rtol=0.008)
    assert ga[0][0].count_nonzero() == 0
    assert not entropy.requires_grad


@pytest.mark.parametrize("zero_out_wgrad", [False, True])
def test_megatron_main_grad_accumulates_multiple_microbatches(zero_out_wgrad):
    import fused_weight_gradient_mlp_cuda

    torch.manual_seed(321)
    w = torch.nn.Parameter(torch.randn(257, 64, device="cuda", dtype=torch.bfloat16) * 0.2)
    w.main_grad = torch.zeros_like(w, dtype=torch.float32)
    w.grad_added_to_main_grad = False
    w.zero_out_wgrad = zero_out_wgrad
    reference = torch.zeros_like(w.main_grad)

    # The actual Megatron DDP hook uses this contract, including the zero_out_wgrad branch.
    def consume_grad(p):
        if not p.grad_added_to_main_grad or p.zero_out_wgrad:
            p.main_grad.add_(p.grad)
        p.grad = None

    w.register_post_accumulate_grad_hook(consume_grad)
    for _ in range(3):
        h = (torch.randn(65, 64, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_()
        ids = torch.randint(257, (65, 9), device="cuda")
        ids[:, 1] = ids[:, 0]
        ids[0] = -1
        g = torch.randn(65, 9, device="cuda")
        z = torch.nn.functional.linear(h.detach(), w.detach()).float().requires_grad_()
        values, _ = selected_log_probs(z, ids, 0.8)
        dz = torch.autograd.grad((values * g).sum(), z)[0].to(w.dtype)
        fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(h.detach(), dz, reference)
        actual, _ = selected_log_probs_from_hidden(h.float(), w, ids, 0.8, 7)
        (actual * g).sum().backward()
        assert w.grad_added_to_main_grad and w.grad is None
        torch.testing.assert_close(w.main_grad, reference, atol=3e-5, rtol=3e-5)


@pytest.mark.parametrize("score_centering", [False, True])
@pytest.mark.parametrize("use_rollout_logprobs", [False, True])
def test_policy_loss_chunked_full_matches_dense(score_centering, use_rollout_logprobs, monkeypatch):
    from megatron.core import mpu
    from test_score_centering import args, make_batch

    from slime.backends.megatron_utils import delta_rl
    from slime.backends.megatron_utils.cp_utils import get_sum_of_sample_mean
    from slime.backends.megatron_utils.loss import policy_loss_function

    monkeypatch.setattr(mpu, "get_tensor_model_parallel_group", lambda: None, raising=False)
    monkeypatch.setattr(mpu, "get_tensor_model_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setattr(mpu, "get_context_parallel_world_size", lambda: 1, raising=False)
    monkeypatch.setenv("SLIME_FUSED_SC", "1")
    batch = make_batch()
    for key, values in batch.items():
        if isinstance(values, list):
            batch[key] = [v.cuda() if isinstance(v, torch.Tensor) else v for v in values]
    h = (torch.randn(1, 16, 64, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_()
    w = (torch.randn(12, 64, device="cuda", dtype=torch.bfloat16) * 0.2).requires_grad_()
    monkeypatch.setattr(delta_rl, "output_weight", lambda: w)
    a = args(use_score_centering=score_centering, pg_loss_type="reinforce" if score_centering else "ppo",
             calculate_per_token_loss=not score_centering, eps_clip_high=0.28,
             use_rollout_logprobs=use_rollout_logprobs)
    reduce = get_sum_of_sample_mean(
        batch["total_lengths"], batch["response_lengths"], batch["loss_masks"], batch["rollout_mask_sums"]
    )
    results = []
    for chunk in [0, 7]:
        a.delta_rl_output_chunk_size = chunk
        output = h.float() if chunk else torch.nn.functional.linear(h, w).float()
        loss, metrics = policy_loss_function(a, batch, output, reduce)
        results.append((loss, metrics, torch.autograd.grad(loss, (h, w))))
    torch.testing.assert_close(results[0][0], results[1][0], atol=3e-6, rtol=3e-6)
    for key in results[0][1]:
        torch.testing.assert_close(results[0][1][key], results[1][1][key], atol=3e-6, rtol=3e-6)
    for dense, chunked in zip(results[0][2], results[1][2], strict=True):
        torch.testing.assert_close(dense, chunked, atol=0.002, rtol=0.008)

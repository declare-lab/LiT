"""Assertions and synthetic rewards for bounded integration checks, never benchmarks."""

import hashlib
import json
import os
from pathlib import Path

import torch

_base_probe = None
_last_gradient_count = 0
_registered = False


def _check_gradient(grad):
    global _last_gradient_count
    if not torch.isfinite(grad).all():
        raise RuntimeError("Nonfinite delta-rl gradient")
    _last_gradient_count += 1
    return grad


def before_train(args, rollout_id, step_id, model, optimizer, scheduler):
    global _base_probe, _registered
    from safetensors.torch import load_file

    from slime.backends.megatron_utils.delta_rl import checkpoint_directory
    from slime.backends.megatron_utils.update_weight.common import named_params_and_buffers

    first_call = _base_probe is None
    named = [(name, p) for chunk in model for name, p in chunk.named_parameters()]
    assert all(p.requires_grad == name.endswith(".delta_rl.values") for name, p in named)
    # Frozen weights have no grad storage; native optimizer/DDP only owns K leaves.
    for _name, p in named:
        if p.requires_grad:
            assert p.main_grad.dtype == torch.float32
            assert p.main_grad.shape == p.shape
            if not _registered:
                p.register_hook(_check_gradient)
        else:
            assert p.grad is None and getattr(p, "main_grad", None) is None
    _registered = True
    probe = torch.cat(
        [p.detach().flatten()[:: max(1, p.numel() // 64)][:64] for name, p in named if not p.requires_grad]
    ).cpu()
    if _base_probe is not None:
        assert torch.equal(probe, _base_probe), "Frozen base changed"
        assert _last_gradient_count > 0
    _base_probe = probe
    weights = dict(named_params_and_buffers(args, model))
    delta = {name: p.detach().cpu().contiguous() for name, p in weights.items() if ".delta_rl." in name}
    for chunk in model:
        for name, tensor in chunk.named_buffers():
            if ".delta_rl.bandit_" in name:
                delta[name] = tensor.detach().cpu().contiguous()
    norm = sum(float(p.float().norm()) for name, p in delta.items() if name.endswith(".values"))
    first_moment = 0.0
    for group in optimizer.param_groups:
        assert group.get("wd_mult", 1) == 1, "Delta weight decay was excluded by the 1-D heuristic"
        assert group["weight_decay"] == args.weight_decay
    for opt in getattr(optimizer, "chained_optimizers", [optimizer]):
        for group in opt.optimizer.param_groups:
            assert all(p.dtype == torch.float32 for p in group["params"]), "Adam master weights must be FP32"
        for state in opt.optimizer.state.values():
            if "exp_avg" in state:
                assert state["exp_avg"].dtype == torch.float32
                assert state["exp_avg_sq"].dtype == torch.float32
                first_moment += float(state["exp_avg"].abs().sum())
    if rollout_id > 0:
        assert norm > 0 and first_moment > 0, "No delta update / optimizer state"
    restored = False
    if first_call and rollout_id > 0:
        saved = load_file(str(checkpoint_directory(args, args.load) / "delta_rl.safetensors"))
        assert set(saved) == set(delta)
        for name in saved:
            torch.testing.assert_close(delta[name], saved[name], rtol=0, atol=0)
        restored = True
    support_digest = hashlib.sha256()
    for name in sorted(delta):
        if name.endswith("linear_indices"):
            support_digest.update(delta[name].numpy().tobytes())
    record = dict(
        rollout_id=rollout_id,
        trainable_parameters=sum(p.numel() for name, p in named if p.requires_grad),
        delta_norm=norm,
        optimizer_first_moment_abs_sum=first_moment,
        fp32_main_gradients=True,
        weight_decay=args.weight_decay,
        base_frozen=True,
        base_probe_unchanged=True,
        support_sha256=support_digest.hexdigest(),
        restored_adapter_exact=restored,
        observed_gradient_hooks=_last_gradient_count,
    )
    path = Path(os.environ["SLIME_RUN_DIR"]) / f"audit-rank{torch.distributed.get_rank()}.jsonl"
    with path.open("a") as stream:
        stream.write(json.dumps(record) + "\n")


async def reward(args, sample, **kwargs):
    # Alternating within every prompt group ensures nonzero GRPO advantages.
    return float(sample.index % 2)


async def eval_reward(args, sample, **kwargs):
    from slime.rollout.rm_hub.deepscaler import get_deepscaler_rule_based_reward

    return get_deepscaler_rule_based_reward(sample.response, sample.label)

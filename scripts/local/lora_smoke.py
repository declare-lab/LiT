"""Synthetic reward for integration checks ONLY; never use for math benchmarks."""

import json
import os
from pathlib import Path

import torch

_base_probe = None


def before_train(args, rollout_id, step_id, model, optimizer, scheduler):
    global _base_probe
    first_call = _base_probe is None
    params = [p for chunk in model for p in chunk.parameters()]
    named = [(n, p) for chunk in model for n, p in chunk.named_parameters()]
    assert all((".lora.adapters." in n) == p.requires_grad for n, p in named)
    probe = torch.cat(
        [p.detach().flatten()[:: max(1, p.numel() // 64)][:64] for n, p in named if not p.requires_grad]
    ).cpu()
    if _base_probe is not None:
        assert torch.equal(probe, _base_probe), "Frozen base weights changed"
    _base_probe = probe
    b_norm = sum(float(p.detach().float().norm()) for n, p in named if n.endswith(".B"))
    if rollout_id > 0:
        assert b_norm > 0, "Adapter did not update"
    optimizers = getattr(optimizer, "chained_optimizers", [optimizer])
    moment_sum = sum(
        float(state["exp_avg"].abs().sum())
        for opt in optimizers
        for state in opt.optimizer.state.values()
        if "exp_avg" in state
    )
    if rollout_id > 0:
        assert moment_sum > 0, "Optimizer moments were not restored/updated"
    restored = False
    if first_call and rollout_id > 0:
        from safetensors.torch import load_file

        from slime.backends.megatron_utils.lora import _specs
        from slime.backends.megatron_utils.update_weight.common import named_params_and_buffers

        weights = dict(named_params_and_buffers(args, model))
        saved = load_file(str(Path(args.load) / f"iter_{rollout_id - 1:07d}/adapter/adapter_model.safetensors"))
        for name in weights:
            if not name.endswith(".weight"):
                continue
            prefix = name.removesuffix(".weight")
            for target, _, _, _, hf_name in _specs(args, prefix):
                for source, dest in (("A", "lora_A"), ("B", "lora_B")):
                    torch.testing.assert_close(
                        weights[f"{prefix}.lora.adapters.{target}.{source}"].detach().cpu(),
                        saved[f"base_model.model.{hf_name}.{dest}.weight"],
                        rtol=0,
                        atol=0,
                    )
        restored = True
    record = {
        "rollout_id": rollout_id,
        "trainable_parameters": sum(p.numel() for p in params if p.requires_grad),
        "base_frozen": True,
        "base_probe_unchanged": True,
        "adapter_b_norm_sum": b_norm,
        "packed_projection_modules": sum(
            bool(getattr(module, "pack_projections", False)) for chunk in model for module in chunk.modules()
        ),
    }
    record.update(optimizer_first_moment_abs_sum=moment_sum, restored_adapter_exact=restored)
    rank = torch.distributed.get_rank()
    with (Path(os.environ["SLIME_RUN_DIR"]) / f"audit-rank{rank}.jsonl").open("a") as f:
        f.write(json.dumps(record) + "\n")


async def reward(args, sample, **kwargs):
    # Guaranteed nonconstant groups, so a short rollout exercises real updates.
    return float(sample.index % 2)


async def eval_reward(args, sample, **kwargs):
    from slime.rollout.rm_hub.deepscaler import get_deepscaler_rule_based_reward

    return get_deepscaler_rule_based_reward(sample.response, sample.label)

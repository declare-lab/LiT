"""Bounded operator comparison inside new, real 7e-5 training updates.

Every update remains part of the experiment; no replay or extra optimizer step.
Other learning rates and updates >= 8 use the validated fused operators.
"""

import json
import os
import time
from contextlib import nullcontext
from pathlib import Path

import torch

_installed = False
_base_probe = None


def _set_variant(rollout_id):
    compare = Path(os.environ["SLIME_RUN_DIR"]).name == "lr-7e-5" and rollout_id < 8
    fused = not compare or rollout_id % 2 == 1
    os.environ["SLIME_FUSED_SC"] = "1" if fused else "0"
    os.environ["SLIME_FUSED_LORA_PACK"] = "1" if fused else "0"
    return fused, compare


def before_train(args, rollout_id, step_id, model, optimizer, scheduler):
    global _installed, _base_probe
    fused, compare = _set_variant(rollout_id)
    rank = torch.distributed.get_rank()
    out = Path(os.environ["SLIME_RUN_DIR"]) / "operator_validation"
    out.mkdir(exist_ok=True)
    if rollout_id in (0, 2):
        named = [(n, p) for chunk in model for n, p in chunk.named_parameters()]
        assert all((".lora.adapters." in n) == p.requires_grad for n, p in named)
        probe = torch.cat([p.detach().flatten()[:16] for n, p in named if not p.requires_grad]).cpu()
        if _base_probe is not None:
            assert torch.equal(probe, _base_probe), "Frozen base changed"
        _base_probe = probe
        bnorm = torch.stack([p.detach().float().square().sum() for n, p in named if n.endswith(".B")]).sum().item()
        if rollout_id > 0:
            assert bnorm > 0, "LoRA B did not update"
        (out / f"audit-rank{rank}-step{rollout_id}.json").write_text(
            json.dumps({"base_frozen": True, "base_probe_unchanged": True, "B_squared_norm": bnorm}) + "\n"
        )
    if rank == 0 and rollout_id < 9:
        print(f"OPERATOR_VARIANT rollout_id={rollout_id} fused={fused} comparison={compare}", flush=True)
    if _installed:
        return
    from slime.backends.megatron_utils import model as training
    from slime.observability.timer import Timer
    from slime.utils.flops_utils import calculate_fwd_flops

    original = training.train_one_step

    def measured(*pos, **kwargs):
        cfg, rid = pos[:2]
        enabled, comparison = _set_variant(rid)
        capture = comparison and rid in (2, 3) and rank == 0
        # Keep instrumentation bounded; normal training runs unwrapped afterwards.
        if rid >= 12:
            return original(*pos, **kwargs)
        prof = (
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
            )
            if capture
            else None
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with prof if prof is not None else nullcontext():
            with torch.profiler.record_function("real_training_update"):
                result = original(*pos, **kwargs)
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        lengths = Timer().seq_lens
        tokens = sum(lengths)
        h, q, kv = cfg.hidden_size, cfg.num_attention_heads * cfg.kv_channels, cfg.num_query_groups * cfg.kv_channels
        linear = (
            cfg.num_layers * (2 * h * (q + 2 * kv) + 2 * h * q + 6 * h * cfg.ffn_hidden_size) + 2 * h * cfg.vocab_size
        )
        old_linear = linear - cfg.num_layers * 2 * h * (q - h)
        attention = calculate_fwd_flops(lengths, cfg) - old_linear * tokens
        trainable = sum(p.numel() for chunk in pos[4] for p in chunk.parameters() if p.requires_grad)
        useful = 2 * linear * tokens + 3 * attention + 6 * trainable * tokens
        tflops = useful / torch.distributed.get_world_size() / elapsed / 1e12
        row = dict(
            rollout_id=rid,
            completed_updates=rid + 1,
            fused=enabled,
            comparison=comparison,
            profiled=capture,
            exclude_from_timing=rid < 4,
            seconds=elapsed,
            global_tokens=tokens,
            lora_useful_tflops_estimate=tflops,
            lora_mfu_estimate=tflops / 989.5,
            max_allocated_bytes=torch.cuda.max_memory_allocated(),
            max_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        with (out / f"rank{rank}.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        if rank == 0 and getattr(cfg, "use_wandb", False):
            import wandb

            if wandb.run is not None:
                wandb.define_metric("operator/completed_updates")
                wandb.define_metric("operator/*", step_metric="operator/completed_updates")
                wandb.log({f"operator/{k}": v for k, v in row.items()})
        if prof is not None:
            prof.export_chrome_trace(str(out / f"step-{rid}-fused-{int(enabled)}.json"))
            (out / f"step-{rid}-fused-{int(enabled)}.txt").write_text(
                prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=40)
            )
        return result

    training.train_one_step = measured
    _installed = True

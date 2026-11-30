"""Fixed-input, warmed full-model training comparison; no rollout or math scores."""

import json
import os
import subprocess
import time
from contextlib import nullcontext
from pathlib import Path

import torch

_installed = False


def before_train(args, rollout_id, step_id, model, optimizer, scheduler):
    global _installed
    import slime.utils.delta_rl as sparse
    from slime.backends.megatron_utils import model as training

    sparse._USE_TILED_KERNELS = bool(rollout_id % 2)
    if _installed:
        return
    _installed = True
    original = training.train_one_step
    rank = torch.distributed.get_rank()
    named = [(n, p) for chunk in model for n, p in chunk.named_parameters()]
    assert all(p.requires_grad == n.endswith(".delta_rl.values") for n, p in named)
    assert all(p.main_grad.dtype == torch.float32 for n, p in named if p.requires_grad)

    def measured(*pos, **kwargs):
        rid = pos[1]
        sparse._USE_TILED_KERNELS = bool(rid % 2)
        # First two updates warm both code paths. Separate traces from timing.
        capture = rid in (6, 7) and rank == 0
        prof = (
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            )
            if capture
            else None
        )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = time.perf_counter()
        with prof if prof is not None else nullcontext():
            result = original(*pos, **kwargs)
            torch.cuda.synchronize()
        row = dict(
            rollout_id=rid,
            tiled=sparse._USE_TILED_KERNELS,
            seconds=time.perf_counter() - start,
            profiled=capture,
            warmup=rid < 2,
            grad_norm=float(result[1]),
            max_allocated_bytes=torch.cuda.max_memory_allocated(),
            max_reserved_bytes=torch.cuda.max_memory_reserved(),
        )
        assert torch.isfinite(torch.tensor(row["grad_norm"]))
        out = Path(os.environ["SLIME_RUN_DIR"])
        with (out / f"timing-rank{rank}.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        if prof is not None:
            prof.export_chrome_trace(str(out / f"step-{rid}.trace.json"))
            (out / f"step-{rid}.txt").write_text(
                prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=60)
            )
        return result

    training.train_one_step = measured


def main():
    root = Path(__file__).resolve().parents[2]
    out = root / "runs/delta-rl-speed/training-fixed"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "train.log").exists():
        raise RuntimeError("Preserve existing benchmark")
    command = [
        "bash",
        "scripts/local/run_qwen3_4b_delta_rl_sc.sh",
        "--actor-num-gpus-per-node",
        "2",
        "--num-rollout",
        "8",
        "--start-rollout-id",
        "0",
        "--skip-eval-before-train",
        "--eval-interval",
        "999999",
        "--load",
        str(root / "runs/delta-rl-validation/smoke/checkpoints"),
        "--use-checkpoint-opt-param-scheduler",
        "--load-debug-rollout-data",
        str(root / "runs/lora-validation/performance-fixed/fixed-batch.pt"),
        "--load-debug-rollout-data-subsample",
        "0.0625",
        "--rollout-batch-size",
        "2",
        "--global-batch-size",
        "16",
        "--custom-megatron-before-train-step-hook-path",
        "scripts.local.benchmark_delta_training.before_train",
    ]
    (out / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES="0,1", WANDB_MODE="disabled", SLIME_RUN_DIR=str(out), RAY_ADDRESS="local"
    )
    with (out / "train.log").open("w") as log:
        result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    (out / "status.json").write_text(json.dumps(dict(exit_code=result.returncode, synthetic_data=True)) + "\n")
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

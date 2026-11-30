"""One bounded resumed validation update with native TE/SC/sparse CUDA tracing."""

import json
import os
import subprocess
from pathlib import Path

import torch


def before_train(args, rollout_id, step_id, model, optimizer, scheduler):
    from scripts.local.delta_rl_smoke import before_train as audit
    from slime.backends.megatron_utils import model as training

    audit(args, rollout_id, step_id, model, optimizer, scheduler)
    if torch.distributed.get_rank() != 0:
        return
    original = training.get_forward_backward_func

    def factory():
        training.get_forward_backward_func = original
        forward_backward = original()

        def measured(*pos, **kwargs):
            out = Path(os.environ["SLIME_RUN_DIR"])
            torch.cuda.reset_peak_memory_stats()
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                with torch.profiler.record_function("delta_rl_native_forward_backward"):
                    result = forward_backward(*pos, **kwargs)
                torch.cuda.synchronize()
            prof.export_chrome_trace(str(out / "native.trace.json"))
            (out / "native.txt").write_text(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=80))
            events = [
                dict(name=e.key, calls=e.count, cuda_us=e.self_device_time_total)
                for e in prof.key_averages()
                if e.self_device_time_total > 0
            ]
            (out / "native-kernels.json").write_text(json.dumps(events, indent=2) + "\n")
            (out / "memory.json").write_text(
                json.dumps(
                    dict(
                        max_allocated_bytes=torch.cuda.max_memory_allocated(),
                        max_reserved_bytes=torch.cuda.max_memory_reserved(),
                        scope="rank0 profiled short validation update; not 8192-token production peak",
                    )
                )
                + "\n"
            )
            return result

        return measured

    training.get_forward_backward_func = factory


def main():
    root = Path(__file__).resolve().parents[2]
    source = root / "runs/delta-rl-validation/smoke"
    out = root / "runs/delta-rl-operator-audit/runtime"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "checkpoints/latest_checkpointed_iteration.txt").exists():
        raise RuntimeError("Audit already completed; preserve its checkpoint")
    command = json.loads((source / "validation.json").read_text())[-1]["command"]
    command += [
        "--load",
        str(source / "checkpoints"),
        "--num-rollout",
        "4",
        "--custom-megatron-before-train-step-hook-path",
        "scripts.local.profile_delta_rl_runtime.before_train",
    ]
    (out / "command.json").write_text(json.dumps(command, indent=2) + "\n")
    env = dict(os.environ, SLIME_RUN_DIR=str(out), WANDB_MODE="disabled", RAY_ADDRESS="local")
    with (out / "runtime.log").open("w") as log:
        result = subprocess.run(command, cwd=root, env=env, stdout=log, stderr=subprocess.STDOUT)
    (out / "status.json").write_text(json.dumps(dict(exit_code=result.returncode, benchmark_results=False)) + "\n")
    raise SystemExit(result.returncode)


if __name__ == "__main__":
    main()

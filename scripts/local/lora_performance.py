"""Fixed-input, training-only benchmark. Synthetic data; NOT a math experiment."""

import argparse
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path
from types import MethodType

import psutil
import torch

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/lora-validation/performance-fixed"
_profile = None
_profile_mode = None
_current_forward = None
_operator_wrapped = False


def _install_operator_measurement():
    """Benchmark-only instrumentation: profile exactly one training update."""
    global _operator_wrapped
    if _operator_wrapped:
        return
    from contextlib import nullcontext

    from slime.backends.megatron_utils import model as training

    original = training.train_one_step

    def measured(*args, **kwargs):
        rollout_id = args[1]
        rank = torch.distributed.get_rank()
        do_profile = rank == 0 and rollout_id in (8, 11)
        profile = (
            torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
                record_shapes=False,
            )
            if do_profile
            else None
        )
        torch.cuda.synchronize()
        start = time.perf_counter()
        with profile if profile is not None else nullcontext():
            with torch.profiler.record_function("operator_benchmark_train_update"):
                result = original(*args, **kwargs)
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        out = Path(os.environ["SLIME_RUN_DIR"])
        with (out / f"operator-timing-rank{rank}.jsonl").open("a") as stream:
            stream.write(
                json.dumps(
                    {
                        "rollout_id": rollout_id,
                        "variant": rollout_id % 4,
                        "seconds": elapsed,
                        "profiled": do_profile,
                        "max_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "max_reserved_bytes": torch.cuda.max_memory_reserved(),
                    }
                )
                + "\n"
            )
        if profile is not None:
            profile.export_chrome_trace(str(out / f"operator-profile-{rollout_id}.json"))
            (out / f"operator-profile-{rollout_id}.txt").write_text(
                profile.key_averages().table(sort_by="self_cuda_time_total", row_limit=40)
            )
        return result

    training.train_one_step = measured
    _operator_wrapped = True


def log_rollout(rollout_id, args, samples, extra_metrics, rollout_time):
    """Change only packing, before RolloutManager builds the DP schedule."""
    budgets = os.environ.get("LORA_PERF_ALTERNATE_TOKENS")
    if budgets:
        choices = [int(value) for value in budgets.split(",")]
        args.max_tokens_per_gpu = choices[rollout_id % len(choices)]
        print(f"PERF_TOKEN_BUDGET rollout_id={rollout_id} tokens={args.max_tokens_per_gpu}", flush=True)
    if os.environ.get("LORA_PERF_LIVE"):
        rows = []
        for sample in samples:
            prompt_length = len(sample.tokens) - sample.response_length
            rows.append(
                {
                    "index": sample.index,
                    "group_index": sample.group_index,
                    "prompt_sha256": hashlib.sha256(json.dumps(sample.tokens[:prompt_length]).encode()).hexdigest(),
                    "prompt_tokens": prompt_length,
                    "response_tokens": sample.response_length,
                    "reward": sample.reward,
                    "status": sample.status.name,
                    "weight_versions": sample.weight_versions,
                    "has_score_centering_topk": sample.rollout_topk_token_ids is not None
                    and sample.rollout_topk_log_probs is not None,
                }
            )
        (Path(os.environ["SLIME_RUN_DIR"]) / f"rollout-audit-{rollout_id}.json").write_text(
            json.dumps(rows, indent=2) + "\n"
        )
    return False  # Keep native rollout metrics.


def before_train(args, rollout_id, step_id, model, optimizer, scheduler):
    global _profile, _profile_mode, _current_forward
    rank = torch.distributed.get_rank()
    if rollout_id:
        with (Path(os.environ["SLIME_RUN_DIR"]) / f"memory-rank{rank}.jsonl").open("a") as out:
            out.write(
                json.dumps(
                    {
                        "previous_rollout_id": rollout_id - 1,
                        "max_allocated_bytes": torch.cuda.max_memory_allocated(),
                        "max_reserved_bytes": torch.cuda.max_memory_reserved(),
                    }
                )
                + "\n"
            )
    torch.cuda.reset_peak_memory_stats()
    if os.environ.get("LORA_PERF_LIVE"):
        from scripts.local.lora_smoke import before_train as audit

        audit(args, rollout_id, step_id, model, optimizer, scheduler)
    mode = os.environ.get("LORA_PERF_MODE")
    if mode == "operator-alternating":
        # 0: legacy, 1: joint SC, 2: fused packing, 3: both.
        variant = rollout_id % 4
        os.environ["SLIME_FUSED_SC"] = "1" if variant in (1, 3) else "0"
        os.environ["SLIME_FUSED_LORA_PACK"] = "1" if variant in (2, 3) else "0"
        _install_operator_measurement()
        mode = "current"
    if mode == "alternating":
        mode = "legacy" if rollout_id % 2 == 0 else "current"
    elif mode == "packed-alternating":
        mode = "unpacked" if rollout_id % 2 == 0 else "packed"
    if mode != "full":
        from scripts.local.benchmark_lora_kernels import legacy

        from slime.backends.megatron_utils.lora import CanonicalLoRA, _flattened_frozen_output_forward

        if _current_forward is None:
            _current_forward = CanonicalLoRA.forward
        if mode == "packed":
            from scripts.local.benchmark_packed_lora import packed

            CanonicalLoRA.forward = packed
        elif mode == "unpacked":
            CanonicalLoRA.forward = CanonicalLoRA.unpacked_forward
        else:
            CanonicalLoRA.forward = legacy if mode == "legacy" else _current_forward
        for chunk in model:
            for name, module in chunk.named_modules():
                if name.endswith("output_layer") and hasattr(module, "_forward_impl"):
                    function = type(module)._forward_impl if mode == "legacy" else _flattened_frozen_output_forward
                    module._forward_impl = MethodType(function, module)
    if torch.distributed.get_rank() == 0:
        print(f"PERF_VARIANT rollout_id={rollout_id} mode={mode}", flush=True)
    if not os.environ.get("LORA_PERF_PROFILE") or torch.distributed.get_rank() != 0:
        return
    if _profile is not None:
        _profile.stop()
        out = Path(os.environ["SLIME_RUN_DIR"])
        (out / f"profile-{_profile_mode}.txt").write_text(
            _profile.key_averages().table(sort_by="self_cuda_time_total", row_limit=80)
        )
        _profile.export_chrome_trace(str(out / f"profile-{_profile_mode}.json"))
        _profile = None
    if rollout_id == 2 or (rollout_id == 3 and os.environ.get("LORA_PERF_MODE") == "alternating"):
        _profile = torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA], record_shapes=True
        )
        _profile.start()
        _profile_mode = mode


def make_batch(path):
    from slime.utils.types import Sample

    torch.manual_seed(42)
    # 256 fixed sequences, 128 prompt + 6400 response tokens. Same SC top-k=128
    # tensors, nonconstant group rewards, and order in every comparison.
    length = 6400
    ids = torch.arange(128, dtype=torch.int32).repeat(length, 1)
    logp = torch.full((length, 128), -8.0)
    samples = []
    for index in range(256):
        tokens = torch.randint(1000, 2000, (length + 128,)).tolist()
        sample = Sample(
            index=index,
            group_index=index // 8,
            tokens=tokens,
            response_length=length,
            reward=float(index % 2),
            status=Sample.Status.COMPLETED,
            rollout_log_probs=[-8.0] * length,
            rollout_topk_token_ids=ids,
            rollout_topk_log_probs=logp,
        )
        samples.append(sample.to_dict())
    torch.save({"samples": samples}, path)


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "--mode",
        choices=[
            "full",
            "legacy",
            "current",
            "unpacked",
            "alternating",
            "packed",
            "packed-alternating",
            "operator-alternating",
        ],
        required=True,
    )
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--steps", type=int, default=4)
    parser.add_argument("--samples", type=int, choices=[32, 64, 128, 256], default=256)
    parser.add_argument("--tag", default="")
    parser.add_argument("--live", action="store_true", help="Bounded real rollout test; not a sweep")
    parser.add_argument("--recompute", choices=["full", "none"], default="full")
    parser.add_argument("--max-tokens-per-gpu", type=int, default=9216)
    parser.add_argument("--rollout-gpus-per-engine", type=int, choices=[1, 2], default=2)
    parser.add_argument("--alternate-token-budgets", type=int, nargs=2)
    options = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    batch = OUT / "fixed-batch.pt"
    if not batch.exists():
        make_batch(batch)
    directory = OUT / (options.mode + ("-profile" if options.profile else "") + options.tag)
    directory.mkdir(exist_ok=True)
    if (directory / "train.log").exists():
        raise RuntimeError(f"Preserving previous results: {directory}")
    env = dict(
        os.environ,
        SLIME_RUN_DIR=str(directory),
        RAY_ADDRESS="local",
        RAY_TMPDIR="/tmp/sp-" + hashlib.sha256(directory.name.encode()).hexdigest()[:8],
        LORA_PERF_MODE=options.mode,
        TRAIN_RECOMPUTE=options.recompute,
        LORA_RANK="0" if options.mode == "full" else "16",
        LORA_LR="1e-6" if options.mode == "full" else "5e-5",
        PYTHONPYCACHEPREFIX="/tmp/slime-sweep-pycache",
    )
    env.pop("LORA_RANK_PATTERN", None)
    env.pop("LORA_PERF_ALTERNATE_TOKENS", None)
    if options.alternate_token_budgets:
        if options.live or min(options.alternate_token_budgets) <= 0:
            parser.error("Alternating token budgets require fixed inputs and positive budgets")
        env["LORA_PERF_ALTERNATE_TOKENS"] = ",".join(map(str, options.alternate_token_budgets))
    if options.live:
        env["LORA_PERF_LIVE"] = "1"
    else:
        env.pop("LORA_PERF_LIVE", None)
    env.pop("LORA_ALPHA", None)
    if options.mode != "full":
        env["LORA_ALPHA"] = "32"
    if options.profile:
        env["LORA_PERF_PROFILE"] = "1"
    else:
        env.pop("LORA_PERF_PROFILE", None)
    command = [
        "bash",
        "scripts/local/run_qwen3_4b_lora_sc.sh",
        "--num-rollout",
        str(options.steps),
        "--skip-eval-before-train",
        "--global-batch-size",
        str(options.samples),
        "--rollout-batch-size",
        str(options.samples // 8),
        "--weight-decay",
        "0.1",
        "--max-tokens-per-gpu",
        str(options.max_tokens_per_gpu),
        "--rollout-num-gpus-per-engine",
        str(options.rollout_gpus_per_engine),
        "--tb-experiment-name",
        "perf-" + directory.name,
        "--custom-megatron-before-train-step-hook-path",
        "scripts.local.lora_performance.before_train",
        "--custom-rollout-log-function-path",
        "scripts.local.lora_performance.log_rollout",
    ]
    if not options.live:
        command += [
            "--load-debug-rollout-data",
            str(batch),
            "--load-debug-rollout-data-subsample",
            str(options.samples / 256),
        ]
    (directory / "command.json").write_text(json.dumps(command, indent=2))
    (directory / "manifest.json").write_text(
        json.dumps(
            {
                "options": vars(options),
                "batch_sha256": None if options.live else hashlib.sha256(batch.read_bytes()).hexdigest(),
                "data_manifest_sha256": hashlib.sha256((ROOT / "data/manifest.json").read_bytes()).hexdigest(),
                "lora_source_sha256": hashlib.sha256(
                    (ROOT / "slime/backends/megatron_utils/lora.py").read_bytes()
                ).hexdigest(),
                "benchmark_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "conditions": (
                    "Bounded real DAPO/deepscaler rollout test; no benchmark math evaluation"
                    if options.live
                    else "Synthetic fixed inputs; shared GPUs permitted; no math evaluation"
                ),
            },
            indent=2,
        )
        + "\n"
    )
    from scripts.local.supervise_lora_sweep import clean_owned_processes

    children = {}
    with (directory / "train.log").open("w") as log:
        process = subprocess.Popen(
            command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
        )
        root = psutil.Process(process.pid)
        start = time.monotonic()
        try:
            while process.poll() is None:
                children.update({p.pid: p for p in root.children(recursive=True)})
                probe = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=index,memory.used,utilization.gpu,power.draw",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=10,
                )
                with (directory / "gpu-load.jsonl").open("a") as load:
                    load.write(json.dumps({"time": time.time(), "gpus": probe.stdout}) + "\n")
                if time.monotonic() - start > 1800:
                    raise TimeoutError("Bounded benchmark exceeded 30 minutes")
                time.sleep(5)
        finally:
            clean_owned_processes(process, root, children)
    print(
        json.dumps({"mode": options.mode, "exit_code": process.returncode, "log": str(directory / "train.log")}),
        flush=True,
    )
    raise SystemExit(process.returncode)


if __name__ == "__main__":
    main()

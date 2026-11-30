"""Serial 32k evaluation of base and existing 100-update models on GPUs 4-7."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import psutil
from scripts.local.supervise_delta_sweep import (
    clean_owned_processes,
    gpu_status,
    read_metrics,
    utc,
    validate_evaluations,
    write_json,
)

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/qwen3-4b-step100-eval32k"
RESPONSE_LIMIT = 32768
EVAL_CONFIG = ROOT / "scripts/local/eval_32k.yaml"
ENTRYPOINT = "scripts/local/run_checkpoint_eval_32k.sh"
CASES = [
    ("base", "Base（未训练）", "—", "qwen3-4b-sc", [], 2),
    ("full-lr1e-6", "全参数", "1e-6", "qwen3-4b-sc", [], 2),
    (
        "lora-lr5e-5",
        "LoRA r16/a32",
        "5e-5",
        "qwen3-4b-lora-r16-a32-sc-lr-sweep-online/lr-5e-5",
        ["--lora-rank", "16", "--lora-alpha", "32"],
        2,
    ),
    (
        "lora-lr6e-5",
        "LoRA r16/a32",
        "6e-5",
        "qwen3-4b-lora-r16-a32-sc-lr-sweep-online/lr-6e-5",
        ["--lora-rank", "16", "--lora-alpha", "32"],
        2,
    ),
    (
        "delta-d003-lr5e-5",
        "Magnitude d=0.003",
        "5e-5",
        "qwen3-4b-delta-rl-d0.003-sc-lr-sweep/lr-5e-5",
        ["--delta-rl-density", ".003", "--delta-rl-backend", "compact-h2"],
        1,
    ),
    (
        "delta-d003-lr6e-5",
        "Magnitude d=0.003",
        "6e-5",
        "qwen3-4b-delta-rl-d0.003-sc-lr-sweep/lr-6e-5",
        ["--delta-rl-density", ".003", "--delta-rl-backend", "compact-h2"],
        1,
    ),
    (
        "delta-d009-lr1e-6",
        "Magnitude d=0.009",
        "1e-6",
        "qwen3-4b-delta-rl-d0.009-4gpu-sc-lr-sweep/lr-1e-6",
        ["--delta-rl-density", ".009", "--delta-rl-backend", "compact-h2"],
        1,
    ),
    (
        "delta-d009-lr5e-5",
        "Magnitude d=0.009",
        "5e-5",
        "qwen3-4b-delta-rl-d0.009-4gpu-sc-lr-sweep/lr-5e-5",
        ["--delta-rl-density", ".009", "--delta-rl-backend", "compact-h2"],
        1,
    ),
    (
        "delta-d009-lr6e-5",
        "Magnitude d=0.009",
        "6e-5",
        "qwen3-4b-delta-rl-d0.009-4gpu-sc-lr-sweep/lr-6e-5",
        ["--delta-rl-density", ".009", "--delta-rl-backend", "compact-h2"],
        1,
    ),
]


def complete(path):
    manifest = path / "loaded_checkpoint.json"
    if not manifest.exists():
        return False
    m = json.loads(manifest.read_text())
    step = 0 if path.name == "base" else 100
    if step == 0 and (
        m.get("model_kind") != "base" or Path(m["checkpoint"]).resolve() != (ROOT / "model/Qwen3-4B").resolve()
    ):
        return False
    return (
        m["additional_training_updates"] == 0
        and m["completed_training_updates"] == step
        and m["max_response_len"] == RESPONSE_LIMIT
        and m.get("evaluation_kind", "full") == "full"
        and m["physical_gpu_ids"] == "4,5,6,7"
        and validate_evaluations(path, [step])[0]
    )


def summarize():
    fields = [
        "case",
        "method",
        "lr",
        "max_response_len",
        "math500_accuracy",
        "aime_accuracy",
        "aime_pass16",
        "math500_truncated_ratio",
        "aime_truncated_ratio",
        "math500_mean_response_tokens",
        "aime_mean_response_tokens",
    ]
    rows = []
    for key, method, lr, source, _, _ in CASES:
        for limit, path in [(16384, ROOT / "runs" / source), (RESPONSE_LIMIT, OUT / key)]:
            if path.parent == OUT and not complete(path):
                continue
            r = read_metrics(path).get(0 if key == "base" else 100)
            if not r:
                continue
            m, a = r["math500"], r["aime2024"]
            rows.append(
                [
                    key,
                    method,
                    lr,
                    limit,
                    m["accuracy"],
                    a["accuracy"],
                    a["pass@16"],
                    m["truncated_ratio"],
                    a["truncated_ratio"],
                    m["mean_response_tokens"],
                    a["mean_response_tokens"],
                ]
            )
    with (OUT / "comparison.csv").open("w") as f:
        writer = csv.writer(f)
        writer.writerow(fields)
        writer.writerows(rows)
    lines = [
        f"# Base 与 100-step checkpoints：历史 16k 与 {RESPONSE_LIMIT}-token 完整测评",
        "",
        "MATH-500 500×1；AIME 2024 30×16；temperature=1、top-p=1、top-k=-1；BF16。",
        "仅重新生成与评分，无训练更新。新结果只在两套测评全部完成且生成记录数核验后列入。",
        "",
        "| 方法 | LR | 回答上限 | MATH | AIME accuracy | AIME pass@16 | MATH 截断 | AIME 截断 |",
        "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, method, lr, limit, m, a, p, mt, at, *_ in rows:
        lines.append(f"| {method} | {lr} | {limit} | {m:.2%} | {a:.2%} | {p:.2%} | {mt:.2%} | {at:.2%} |")
    (OUT / "comparison.md").write_text("\n".join(lines) + "\n")


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    plans = []
    for key, method, lr, source, flags, tp in CASES:
        if key == "base":
            src = ROOT / "model/Qwen3-4B"
            assert (src / "config.json").is_file() and any(src.glob("*.safetensors")), src
            path = OUT / key
            path.mkdir(exist_ok=True)
            cmd = ["bash", ENTRYPOINT, "--load", str(src), "--rollout-num-gpus-per-engine", str(tp)]
            plan = dict(
                case=key,
                method=method,
                lr=None,
                source_checkpoint=str(src),
                training_step=0,
                max_response_len=RESPONSE_LIMIT,
                gpu_ids=[4, 5, 6, 7],
                command=cmd,
                additional_training_updates=0,
                original_eval_metrics=str(ROOT / "runs" / source / "eval_metrics.jsonl"),
            )
            write_json(path / "run_config.json", plan)
            plans.append(plan)
            continue
        src = ROOT / "runs" / source / "checkpoints/iter_0000099"
        assert all((src / f).is_file() for f in [".metadata", "common.pt"]), src
        assert any(src.glob("*.distcp")), src
        path = OUT / key
        path.mkdir(exist_ok=True)
        pin = path / "checkpoint-input"
        pin.mkdir(exist_ok=True)
        link = pin / "iter_0000099"
        if not link.exists():
            link.symlink_to(src, target_is_directory=True)
        assert link.resolve() == src.resolve()
        (pin / "latest_checkpointed_iteration.txt").write_text("99\n")
        cmd = ["bash", ENTRYPOINT, "--load", str(pin), "--lr", lr, "--rollout-num-gpus-per-engine", str(tp), *flags]
        plan = dict(
            case=key,
            method=method,
            lr=lr,
            source_checkpoint=str(src),
            training_step=100,
            max_response_len=RESPONSE_LIMIT,
            gpu_ids=[4, 5, 6, 7],
            command=cmd,
            additional_training_updates=0,
            original_eval_metrics=str(ROOT / "runs" / source / "eval_metrics.jsonl"),
        )
        write_json(path / "run_config.json", plan)
        plans.append(plan)
    write_json(
        OUT / "plan.json",
        dict(
            cases=plans,
            wandb="local JSON/CSV; online tracking not enabled for reevaluation",
            port_ranges=dict(sglang_base=25000, model_loader_base=26000, router=28000),
            eval_config_sha256=hashlib.sha256(EVAL_CONFIG.read_bytes()).hexdigest(),
        ),
    )
    summarize()
    return plans


def main(wait_for_lock=False):
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "supervisor.lock").open("w") as lock:
        # A successor can wait for the current queue without interrupting its driver.
        fcntl.flock(lock, fcntl.LOCK_EX if wait_for_lock else fcntl.LOCK_EX | fcntl.LOCK_NB)
        plans = prepare()

        def publish(**data):
            write_json(OUT / "status.json", dict(data, supervisor_pid=os.getpid(), heartbeat_utc=utc()))

        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            for plan in plans:
                key = plan["case"]
                path = OUT / key
                if complete(path):
                    continue
                while any(mem >= 2048 or util >= 10 for _, mem, _, util in gpu_status([4, 5, 6, 7])):
                    publish(state="waiting_for_gpus", case=key)
                    time.sleep(15)
                env = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES="4,5,6,7",
                    SLIME_RUN_DIR=str(path),
                    RAY_ADDRESS="local",
                    RAY_TMPDIR=f"/tmp/e{RESPONSE_LIMIT}-{key}",
                    WANDB_MODE="disabled",
                    PYTHONPYCACHEPREFIX="/tmp/slime-eval32-pycache",
                    SGLANG_SIMPLE_SAMPLING_FLASHINFER="1",
                    SGLANG_BATCHED_TOPK_ROWS="1",
                )
                for k in [
                    "WANDB_RUN_ID",
                    "WANDB_RESUME",
                    "WANDB_SERVICE",
                    "LORA_RANK_PATTERN",
                    "SLIME_EVAL_BASE",
                    "SLIME_EVAL_TRUNCATED_SOURCE",
                ]:
                    env.pop(k, None)
                env["SLIME_EVAL_RESPONSE_LIMIT"] = str(RESPONSE_LIMIT)
                if key == "base":
                    env["SLIME_EVAL_BASE"] = "1"
                log = path / ("eval-" + utc().replace(":", "") + ".log")
                children = {}
                started = time.monotonic()
                with log.open("w") as stream:
                    proc = subprocess.Popen(
                        plan["command"],
                        cwd=ROOT,
                        env=env,
                        stdin=subprocess.DEVNULL,
                        stdout=stream,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                    )
                    root = psutil.Process(proc.pid)
                    try:
                        while proc.poll() is None:
                            try:
                                children.update({p.pid: p for p in root.children(recursive=True)})
                            except psutil.NoSuchProcess:
                                pass
                            state = dict(
                                state="evaluating",
                                case=key,
                                driver_pid=proc.pid,
                                log=str(log),
                                elapsed_seconds=round(time.monotonic() - started),
                                completed_cases=sum(complete(OUT / p["case"]) for p in plans),
                                total_cases=len(plans),
                            )
                            write_json(path / "status.json", dict(state, heartbeat_utc=utc()))
                            publish(**state)
                            if time.monotonic() - started > 4 * 3600:
                                raise RuntimeError(f"{key}: evaluation exceeded 4 hours")
                            time.sleep(5)
                    finally:
                        clean_owned_processes(proc, root, children)
                if proc.returncode or not complete(path):
                    raise RuntimeError(f"{key} failed or incomplete; exit={proc.returncode}; log={log}")
                write_json(path / "status.json", dict(state="completed", heartbeat_utc=utc(), log=str(log)))
                summarize()
            publish(state="completed", completed_cases=len(plans), total_cases=len(plans))
        except KeyboardInterrupt:
            publish(state="stopped")
            return 130
        except Exception as exc:
            if "path" in locals():
                write_json(path / "status.json", dict(state="failed", reason=str(exc), heartbeat_utc=utc()))
            publish(state="failed", reason=str(exc))
            raise


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait-for-lock", action="store_true")
    main(**vars(parser.parse_args()))

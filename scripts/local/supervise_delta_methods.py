"""Durable Magnitude -> LoRA supplement -> Wanda -> LoRA r5/a10 -> Bandit queue.

Attach read-only to the already running Magnitude sweep. New methods get a
bounded native train/save/resume/eval check before any formal learning rate.
Only physical GPUs 0-3 may be used; no global Ray cleanup is performed.
"""

import fcntl
import json
import os
import signal
import subprocess
import time
from pathlib import Path

import psutil
from scripts.local import supervise_delta_sweep as sweep
from scripts.local import supervise_lora_sweep as lora_sweep

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/delta-rl-method-comparison-100steps"
VALIDATION = ROOT / "runs/delta-rl-selection-validation"
LORA_CONFIG = ROOT / "scripts/local/lora_r16_a32_supplement_100steps.json"
LORA_R5_CONFIG = ROOT / "scripts/local/lora_r5_a10_100steps.json"


def paths(selection):
    filename = (
        "delta_rl_d009_4gpu_sweep.json" if selection == "magnitude" else f"delta_rl_{selection}_d009_4gpu_sweep.json"
    )
    config_path = ROOT / "scripts/local" / filename
    config = json.loads(config_path.read_text())
    return config_path, config, ROOT / "runs" / config["name"]


def completed(selection):
    _, config, out = paths(selection)
    return all(sweep.validate_completion(out / f"lr-{lr}", config)[0] for lr in config["learning_rates"])


def publish(**data):
    sweep.write_json(OUT / "status.json", dict(data, supervisor_pid=os.getpid(), heartbeat_utc=sweep.utc()))


def run_stage(label, command, env, timeout):
    children = {}
    with (OUT / f"{label}.log").open("a") as log:
        process = subprocess.Popen(
            command,
            cwd=ROOT,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
        root = psutil.Process(process.pid)
        started = time.monotonic()
        try:
            while process.poll() is None:
                try:
                    children.update({p.pid: p for p in root.children(recursive=True)})
                except psutil.NoSuchProcess:
                    pass
                publish(
                    state="running_stage",
                    stage=label,
                    child_pid=process.pid,
                    elapsed_seconds=round(time.monotonic() - started),
                    log=str(OUT / f"{label}.log"),
                )
                if time.monotonic() - started > timeout:
                    raise RuntimeError(f"{label} exceeded its time limit")
                time.sleep(5)
        finally:
            sweep.clean_owned_processes(process, root, children)
    if process.returncode:
        raise RuntimeError(f"{label} exited {process.returncode}; inspect {OUT}/{label}.log")


def wait_free():
    while True:
        gpu = sweep.gpu_status([0, 1, 2, 3])
        if all(used < 2048 and util < 10 for _, used, _, util in gpu):
            return
        publish(state="waiting_for_gpus", gpu_status=gpu)
        time.sleep(30)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "supervisor.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            while not completed("magnitude"):
                _, config, output = paths("magnitude")
                status = json.loads((output / "status.json").read_text())
                if status.get("state") in ("failed_or_incomplete", "blocked_gpu_access", "stopped_incomplete"):
                    raise RuntimeError(f"Magnitude queue needs intervention: {status}")
                publish(
                    state="waiting_for_magnitude",
                    upstream_status=status,
                    next_methods=["lora-1e-6", "wanda", "bandit"],
                    updates_per_run=100,
                    learning_rates=config["learning_rates"],
                    gpu_ids=[0, 1, 2, 3],
                )
                time.sleep(30)
            lora_config = json.loads(LORA_CONFIG.read_text())
            lora_output = ROOT / "runs" / lora_config["name"]
            if not all(
                lora_sweep.validate_completion(lora_output / f"lr-{lr}", lora_config)[0]
                for lr in lora_config["learning_rates"]
            ):
                wait_free()
                run_stage(
                    "lora-1e-6-supplement",
                    [
                        str(ROOT / ".venv/bin/python"),
                        "-u",
                        "-m",
                        "scripts.local.supervise_lora_sweep",
                        "--config",
                        str(LORA_CONFIG),
                        "--output",
                        str(lora_output),
                    ],
                    dict(os.environ),
                    24 * 3600,
                )
                if not all(
                    lora_sweep.validate_completion(lora_output / f"lr-{lr}", lora_config)[0]
                    for lr in lora_config["learning_rates"]
                ):
                    raise RuntimeError("LoRA supplement has incomplete evaluation/checkpoint artifacts")
            for selection in ("wanda", "bandit"):
                queue_plan = json.loads((OUT / "plan.json").read_text())
                if selection in queue_plan.get("disabled_methods", []):
                    continue
                if selection == "bandit":
                    r5_config = json.loads(LORA_R5_CONFIG.read_text())
                    r5_output = ROOT / "runs" / r5_config["name"]
                    if not all(
                        lora_sweep.validate_completion(r5_output / f"lr-{lr}", r5_config)[0]
                        for lr in r5_config["learning_rates"]
                    ):
                        wait_free()
                        run_stage(
                            "lora-r5-a10",
                            [
                                str(ROOT / ".venv/bin/python"),
                                "-u",
                                "-m",
                                "scripts.local.supervise_lora_sweep",
                                "--config",
                                str(LORA_R5_CONFIG),
                                "--output",
                                str(r5_output),
                            ],
                            dict(os.environ),
                            48 * 3600,
                        )
                        if not all(
                            lora_sweep.validate_completion(r5_output / f"lr-{lr}", r5_config)[0]
                            for lr in r5_config["learning_rates"]
                        ):
                            raise RuntimeError("LoRA r5/a10 has incomplete evaluation/checkpoint artifacts")
                if completed(selection):
                    continue
                wait_free()
                config_path, config, output = paths(selection)
                environment = dict(
                    os.environ,
                    CUDA_VISIBLE_DEVICES="0,1",
                    WANDB_MODE="disabled",
                    RAY_TMPDIR=f"/tmp/slime-delta-{selection}-preflight",
                    RAY_ADDRESS="local",
                    TRAIN_RECOMPUTE="none",
                    TRAIN_OFFLOAD="false",
                )
                proof = VALIDATION / selection / "passed.json"
                if not proof.exists():
                    command = [
                        str(ROOT / ".venv/bin/python"),
                        "-m",
                        "scripts.local.validate_delta_rl_runtime",
                        "--selection",
                        selection,
                        "--density",
                        str(config["density"]),
                        "--output",
                        str(proof.parent),
                    ]
                    if selection == "wanda":
                        command += ["--wanda-stats", config["wanda_stats"]]
                    run_stage(f"{selection}-preflight", command, environment, 7200)
                if not json.loads(proof.read_text()).get("passed"):
                    raise RuntimeError(f"Invalid preflight proof: {proof}")
                wait_free()
                # Formal supervisor enforces online W&B and all four devices.
                command = [
                    str(ROOT / ".venv/bin/python"),
                    "-u",
                    "-m",
                    "scripts.local.supervise_delta_sweep",
                    "--config",
                    str(config_path),
                    "--output",
                    str(output),
                ]
                run_stage(f"{selection}-sweep", command, dict(os.environ), 7 * 24 * 3600)
                if not completed(selection):
                    raise RuntimeError(f"{selection} exited without all requested 100-step evaluations/checkpoints")
            publish(
                state="completed",
                completed_methods=["magnitude", "lora-1e-6", "wanda", "lora-r5-a10", "bandit"],
                updates_per_run=100,
            )
        except KeyboardInterrupt:
            publish(
                state="stopped", reason="Method coordinator interrupted; upstream Magnitude is independently owned"
            )
            return 130
        except Exception as exc:
            publish(state="failed", reason=str(exc))
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

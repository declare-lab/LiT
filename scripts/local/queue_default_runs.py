"""Run default-recipe jobs on two 4-GPU halves, one job per half at a time.

A half is free when no train.py uses its GPUs and their memory is released.
Jobs whose run directory already has a step-100 evaluation are skipped.
State: runs/default-queue/status.json; per-job log in each run directory.
"""

import json
import os
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STATE = ROOT / "runs/default-queue/status.json"
SLOTS = [
    dict(gpus="0,1,2,3", sglang_port=15000, train_port=20000),
    dict(gpus="4,5,6,7", sglang_port=17000, train_port=23000),
]
# Jobs: JSON list of {"name": run-dir name, "env": {launcher env}} given as argv[1].
JOBS = json.loads(Path(sys.argv[1]).read_text()) if len(sys.argv) > 1 else []


def run_dir(job):
    return ROOT / "runs" / job["name"]


def finished(job):
    path = run_dir(job) / "eval_metrics.jsonl"
    return path.exists() and any(json.loads(line)["step"] == 100 for line in path.read_text().splitlines())


def gpus_busy(gpus):
    # A starting job holds little memory for minutes; also treat any live train.py on these GPUs as busy.
    for pid in Path("/proc").iterdir():
        if not pid.name.isdigit():
            continue
        try:
            if b"train.py" not in (pid / "cmdline").read_bytes():
                continue
            env = (pid / "environ").read_bytes().split(b"\0")
        except OSError:
            continue
        if f"CUDA_VISIBLE_DEVICES={gpus}".encode() in env:
            return True
    out = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    used = {int(i): int(m) for i, m in (line.split(", ") for line in out.strip().splitlines())}
    return any(used[int(g)] > 1024 for g in gpus.split(","))


def save(state):
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(state, indent=2) + "\n")


def main():
    state = dict(started=datetime.now(timezone.utc).isoformat(), jobs={})
    pending = [job for job in JOBS if not finished(job)]
    running = {}  # slot index -> (job, process)
    while pending or running:
        for index, (job, process) in list(running.items()):
            if process.poll() is not None:
                name = run_dir(job).name
                state["jobs"][name].update(
                    exit_code=process.returncode,
                    finished=datetime.now(timezone.utc).isoformat(),
                    completed=finished(job),
                )
                del running[index]
                if process.returncode != 0 and not finished(job):
                    # Stop launching on the first real failure (e.g. OOM) instead of burning the queue.
                    state["paused"] = f"{name} exited {process.returncode}"
                    pending.clear()
                save(state)
        for index, slot in enumerate(SLOTS):
            if index in running or not pending or gpus_busy(slot["gpus"]):
                continue
            job = pending.pop(0)
            directory = run_dir(job)
            directory.mkdir(parents=True, exist_ok=True)
            env = dict(
                os.environ,
                **job["env"],
                RUN_NAME=job["name"],
                NUM_GPUS="4",
                CUDA_VISIBLE_DEVICES=slot["gpus"],
                RAY_ADDRESS="local",
                RAY_TMPDIR=f"/tmp/sq{index}",  # AF_UNIX socket paths must stay < 108 bytes
                SLIME_SGLANG_PORT_BASE=str(slot["sglang_port"]),
                SLIME_TRAIN_PORT_BASE=str(slot["train_port"]),
            )
            log = (directory / f"train-{datetime.now(timezone.utc):%Y%m%dT%H%M%S}.log").open("w")
            process = subprocess.Popen(
                ["bash", "scripts/local/run_qwen3_4b_default.sh"],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
            running[index] = (job, process)
            state["jobs"][directory.name] = dict(
                job=job, gpus=slot["gpus"], pid=process.pid, started=datetime.now(timezone.utc).isoformat()
            )
            save(state)
        state["heartbeat"] = datetime.now(timezone.utc).isoformat()
        state["pending"] = [run_dir(job).name for job in pending]
        save(state)
        time.sleep(60)
    state["done"] = datetime.now(timezone.utc).isoformat()
    save(state)


if __name__ == "__main__":
    main()

"""Finish the existing case, validate it, then continue the untested LR queue."""

import json
import subprocess
import time
from pathlib import Path

import psutil
from scripts.local.supervise_lora_sweep import utc, validate_completion, write_json


def main():
    root = Path(__file__).resolve().parents[2]
    out = root / "runs/lora-validation/operator-fix-20260929"
    sweep = root / "runs/qwen3-4b-lora-r16-a32-sc-lr-sweep-online"
    config_path = root / "scripts/local/lora_r16_a32_sweep_online.json"
    deadline = time.monotonic() + 3600
    while time.monotonic() < deadline:
        hold = json.loads((out / "queue-hold.json").read_text())
        if "finished_at" in hold:
            pid = hold["supervisor_pid"]
            try:
                old = psutil.Process(pid)
                alive = old.create_time() == hold["supervisor_create_time"] and old.status() != psutil.STATUS_ZOMBIE
            except psutil.NoSuchProcess:
                alive = False
            if not alive:
                break
        time.sleep(2)
    else:
        raise TimeoutError("Previous case did not complete within one hour")
    config = json.loads(config_path.read_text())
    for lr in ("5e-5", "6e-5"):
        case = sweep / f"lr-{lr}"
        valid, reason = validate_completion(case, config)
        if not valid:
            raise RuntimeError(f"Preserving {lr}; no restart: {reason}")
        status = json.loads((case / "status.json").read_text())
        status.update(
            state="completed",
            reason="All 100/200/300 evaluations and checkpoint 299 validated",
            completed_updates=300,
            validated_utc=utc(),
        )
        write_json(case / "status.json", status)
    command = [
        str(root / ".venv/bin/python"),
        "-u",
        "scripts/local/supervise_lora_sweep.py",
        "--config",
        str(config_path),
        "--output",
        str(sweep),
    ]
    with (out / "resumed-supervisor.log").open("w") as stream:
        process = subprocess.Popen(
            command,
            cwd=root,
            stdin=subprocess.DEVNULL,
            stdout=stream,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    write_json(
        out / "resumed-supervisor.json",
        dict(pid=process.pid, command=command, utc=utc(), first_untested_lr="7e-5", synthetic_training_cancelled=True),
    )
    print(f"Resumed sweep with supervisor {process.pid}; completed LRs are skipped", flush=True)


if __name__ == "__main__":
    main()

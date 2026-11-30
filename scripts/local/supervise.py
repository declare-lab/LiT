"""Run the long experiment independently of a terminal and record completion honestly."""

import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/qwen3-4b-sc"


def status(**values):
    values["updated_utc"] = datetime.now(timezone.utc).isoformat()
    path = OUT / "status.json"
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(values, indent=2) + "\n")
    temp.replace(path)


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "train.log").open("a", buffering=1) as log:
        process = subprocess.Popen(
            ["bash", "scripts/local/run_qwen3_4b_sc.sh"],
            cwd=ROOT,
            env=dict(os.environ, SLIME_RUN_DIR=str(OUT)),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        status(state="running", pid=process.pid, supervisor_pid=os.getpid(), target_steps=1000)
        code = process.wait()
    eval_path = OUT / "eval_metrics.jsonl"
    steps = (
        sorted({json.loads(line)["step"] for line in eval_path.read_text().splitlines()}) if eval_path.exists() else []
    )
    complete = code == 0 and all(step in steps for step in range(100, 1001, 100))
    status(
        state="completed" if complete else "failed_or_incomplete",
        exit_code=code,
        evaluated_steps=steps,
        target_steps=1000,
    )
    raise SystemExit(0 if complete else 1)

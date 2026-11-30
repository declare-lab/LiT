"""Summarize a run's perf.jsonl: wall-clock, per-phase step times and peak GPU memory."""

import json
import sys
from pathlib import Path

KEYS = (
    "perf/step_wall_time",
    "perf/step_time",
    "perf/rollout_time",
    "perf/actor_train_time",
    "perf/update_weights_time",
    "perf/save_model_time",
)
MEMORY = ("perf/device_peak_mem_gib", "perf/train_peak_allocated_gib", "perf/train_peak_reserved_gib")


def summarize(run_dir):
    rows = {}
    for line in (Path(run_dir) / "perf.jsonl").read_text().splitlines():
        row = json.loads(line)
        rows[row["rollout_id"]] = row  # keep the last record after a resume
    rows = [rows[key] for key in sorted(rows)]
    result = {"updates": len(rows), "total_wall_hours": sum(r.get("perf/step_wall_time", 0) for r in rows) / 3600}
    for key in KEYS:
        values = [r[key] for r in rows if key in r]
        if values:
            result[key.removeprefix("perf/") + "_mean"] = sum(values) / len(values)
    for key in MEMORY:
        values = [r[key] for r in rows if key in r]
        if values:
            result[key.removeprefix("perf/") + "_max"] = max(values)
    return result


if __name__ == "__main__":
    print(json.dumps(summarize(sys.argv[1]), indent=2))

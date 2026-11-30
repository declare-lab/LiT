# Per-step summary of an RL run: rollout/train metrics from the train-*.log dict lines + perf.jsonl -> steps.csv.
# Usage: step_summary.py RUN_DIR   (writes RUN_DIR/steps.csv, prints the last rows)
import ast
import csv
import glob
import json
import os
import re
import sys

run = sys.argv[1]
COLS = {
    "reward": ("rollout", "rollout/raw_reward"),
    "len_mean": ("rollout", "rollout/response_len/mean"),
    "len_median": ("rollout", "rollout/response_len/median"),
    "len_max": ("rollout", "rollout/response_len/max"),
    "truncated": ("rollout", "rollout/truncated_ratio"),
    "repetition": ("rollout", "rollout/repetition_frac"),
    "entropy": ("step", "train/entropy_loss"),
    "pg_clipfrac": ("step", "train/pg_clipfrac"),
    "grad_norm": ("step", "train/grad_norm"),
    "kl_real": ("step", "train/delta_kl/kl_real"),
    "kl_alpha": ("step", "train/delta_kl/kl_alpha"),
    "train_rollout_logprob_diff": ("step", "train/train_rollout_logprob_abs_diff"),
    "rollout_s": ("perf", "perf/rollout_time"),
    "train_s": ("perf", "perf/train_time"),
    "step_s": ("perf", "perf/step_wall_time"),
    "elapsed_h": ("perf", "perf/elapsed_wall_time"),
    "decode_tok_s_median": ("perf", "perf/decode/throughput/median"),
    "device_peak_gib": ("perf", "perf/device_peak_mem_gib"),
    "train_peak_alloc_gib": ("perf", "perf/train_peak_allocated_gib"),
    "train_peak_reserved_gib": ("perf", "perf/train_peak_reserved_gib"),
}
rows = {}
pat = re.compile(r" - (rollout|step|perf) (\d+): (\{.*\})\s*$")
for log in sorted(glob.glob(f"{run}/train-*.log")):
    with open(log, errors="replace") as f:
        for line in f:
            m = pat.search(line)
            if m:
                kind, i, d = m.group(1), int(m.group(2)), ast.literal_eval(m.group(3))
                rows.setdefault(i, {}).setdefault(kind, {}).update(d)
                if kind == "perf":  # rollout-manager "perf N" dict: response lengths, rollout time, decode throughput
                    rows[i].setdefault("rollout", {}).update(d)
if os.path.exists(f"{run}/perf.jsonl"):
    with open(f"{run}/perf.jsonl") as f:
        for line in f:
            d = json.loads(line)
            rows.setdefault(d["rollout_id"], {}).setdefault("perf", {}).update(d)
with open(f"{run}/steps.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", *COLS])
    for i in sorted(rows):
        vals = []
        for name, (kind, key) in COLS.items():
            v = rows[i].get(kind, {}).get(key)
            if v is not None and name == "elapsed_h":
                v = v / 3600
            vals.append("" if v is None else f"{v:.4g}")
        w.writerow([i, *vals])
with open(f"{run}/steps.csv") as f:
    lines = f.read().splitlines()
print("\n".join([lines[0], *lines[-5:]] if len(lines) > 6 else lines))

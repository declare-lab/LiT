"""Best learning rate per model / method of the finished TRACE sweeps (default runs, not -fixed).

Usage: select_lr.py   prints "MODEL MODE LR" lines (MODEL base|instruct, MODE delta|lora).
Criterion: OP after all eight tasks with predictions stripped of leading/trailing whitespace (Instruct runs that just
learned 20Minuten, whose references end in a newline, append one to every short answer; the official exact match
scores that 0). Stripped copies are scored into runs/trace-strip/<run>/.
"""
import sys

import glob
import json
import os
import re
import subprocess

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SCORE_PY = os.environ.get("SCORE_PY", sys.executable)
NAME = re.compile(r"trace-(base-raw|instruct)-(lora-r1|delta-d0\.0005)-lr([0-9.e+-]+)$")
best = {}
for path in sorted(glob.glob(f"{ROOT}/runs/trace-*/eval/round7/20Minuten.jsonl")):
    run = path.split("/")[-4]
    m = NAME.match(run)
    if not m:
        continue
    dst = f"{ROOT}/runs/trace-strip/{run}"
    for f in glob.glob(f"{ROOT}/runs/{run}/eval/round*/*.jsonl"):
        out = f.replace(f"{ROOT}/runs/{run}/eval", dst)
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, "w") as w:
            for line in open(f):
                row = json.loads(line)
                row["prediction"] = row["prediction"].strip()
                w.write(json.dumps(row, ensure_ascii=False) + "\n")
    subprocess.run([SCORE_PY, f"{ROOT}/scripts/local/continual/score_trace.py", dst], check=True, capture_output=True)
    op = json.load(open(f"{dst}/scores.json"))["OP"]["7"]
    key = ("base" if m.group(1) == "base-raw" else "instruct", m.group(2).split("-")[0])
    if key not in best or op > best[key][1]:
        best[key] = (m.group(3), op)
for (model, mode), (lr, op) in sorted(best.items()):
    print(model, mode, lr, f"# stripped OP {op:.2f}")

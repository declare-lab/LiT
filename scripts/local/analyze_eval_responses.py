"""Per-run eval summary used in EXPERIMENT_RESULTS.md (2026-10-12/13): accuracy, pass@k, truncation, length,
loop/cycling rate, thinking markers, and paired bootstrap vs a base eval.

Loop/cycling: a truncated response whose last 3000 chars end in >= 3 exact repeats of the same period, or any
response whose last 8000 chars have >= 50% of the lines (>= 25 chars) occurring >= 3 times. (A fixed-size
chunk-uniqueness test misses loops whose period is not a multiple of the chunk, so it is not used.)
Usage: python scripts/local/analyze_eval_responses.py --base <eval dir> [--base-step 0] RUN_EVAL_DIR[:STEP] ...
"""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_to_base import compare  # noqa: E402

MARKERS = re.compile(r"\b(Wait|Hmm|Let me check|Alternatively)\b")


def tail_loop(text):
    s = text[-3000:]
    return any(s[-p:] == s[-2 * p : -p] == s[-3 * p : -2 * p] for p in range(10, 1500))


def repeated_lines(text):
    lines = [line.strip() for line in text[-8000:].split("\n") if len(line.strip()) >= 25]
    if not lines:
        return 0.0
    counts = Counter(lines)
    return sum(counts[line] >= 3 for line in lines) / len(lines)


def cycling(row):
    return (row["status"] == "TRUNCATED" and tail_loop(row["response"])) or repeated_lines(row["response"]) >= 0.5


def summarize(path):
    rows = [json.loads(line) for line in open(path)]
    n, groups = len(rows), defaultdict(list)
    for row in rows:
        groups[row["problem_index"]].append(row["reward"])
    return {
        "acc": 100 * sum(r["reward"] for r in rows) / n,
        "pass@k": 100 * sum(max(v) > 0 for v in groups.values()) / len(groups),
        "trunc%": 100 * sum(r["status"] == "TRUNCATED" for r in rows) / n,
        "len": sum(r["response_length"] for r in rows) / n,
        "cycling%": 100 * sum(map(cycling, rows)) / n,
        "markers": sum(len(MARKERS.findall(r["response"])) for r in rows) / n,
        "think_tag%": 100 * sum("<think>" in r["response"] or "</think>" in r["response"] for r in rows) / n,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", required=True, help="eval dir holding step-<base-step>-{math500,aime2025}.jsonl")
    parser.add_argument("--base-step", type=int, default=0)
    parser.add_argument("runs", nargs="+", help="eval dir, optionally :STEP (default 100)")
    args = parser.parse_args()
    if args.base_step != 0:
        raise SystemExit("compare_to_base expects the base at step-0000; link the base files to that name")
    for spec in args.runs:
        directory, _, step = spec.partition(":")
        step = int(step or 100)
        out = {"run": directory}
        for task in ("math500", "aime2025"):
            out[task] = {k: round(v, 2) for k, v in summarize(f"{directory}/step-{step:04d}-{task}.jsonl").items()}
        delta = compare(args.base, directory, step)
        out["vs_base"] = {
            t: {"delta_pp": round(d["delta_pp"], 2), "ci95_pp": [round(x, 2) for x in d["ci95_pp"]]}
            for t, d in delta.items()
        }
        print(json.dumps(out))


if __name__ == "__main__":
    main()

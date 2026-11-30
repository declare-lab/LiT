"""Paired per-problem bootstrap of a checkpoint's eval against the base eval.

usage: compare_to_base.py BASE_EVAL_DIR RUN_EVAL_DIR STEP
"""

import collections
import json
import random
import sys
from pathlib import Path


def load(path):
    groups = collections.defaultdict(list)
    for line in Path(path).open():
        row = json.loads(line)
        groups[row["problem_index"]].append(row["reward"])
    return {p: sum(v) / len(v) for p, v in groups.items()}


def compare(base_dir, run_dir, step, tasks=("math500", "aime2025"), draws=10000, seed=0):
    rng = random.Random(seed)
    out = {}
    for task in tasks:
        base = load(Path(base_dir) / f"step-0000-{task}.jsonl")
        run = load(Path(run_dir) / f"step-{int(step):04d}-{task}.jsonl")
        diff = [run[p] - base[p] for p in sorted(base)]
        boots = sorted(sum(diff[rng.randrange(len(diff))] for _ in diff) / len(diff) for _ in range(draws))
        out[task] = dict(
            delta_pp=100 * sum(diff) / len(diff),
            ci95_pp=(100 * boots[int(0.025 * draws)], 100 * boots[int(0.975 * draws)]),
            p_not_better=sum(b <= 0 for b in boots) / draws,
        )
    return out


if __name__ == "__main__":
    for task, r in compare(*sys.argv[1:4]).items():
        print(
            f"{task} {r['delta_pp']:+.2f}pp CI[{r['ci95_pp'][0]:+.2f},{r['ci95_pp'][1]:+.2f}] P(<=0)={r['p_not_better']:.3f}",
            end="  ",
        )
    print()

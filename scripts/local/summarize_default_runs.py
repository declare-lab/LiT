"""Markdown table of all default-recipe runs vs the same-precision base (paired bootstrap)."""

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_to_base import compare  # noqa: E402

RUNS = Path(__file__).resolve().parents[2] / "runs"
BASES = {
    "BF16": RUNS / "qwen3-4b-default-lora-r16-lr5e-6/eval",
    "FP16": RUNS / "qwen3-4b-default-fp16-lora-r16-adapter-lr1e-5/eval",
}


def describe(name):
    precision = "FP16" if "-fp16-" in name else "BF16"
    lr = re.search(r"lr([0-9.e-]+)$", name).group(1)
    body = name.replace("qwen3-4b-default-", "").replace("fp16-", "")
    if body.startswith("full"):
        method = "Full"
    elif body.startswith("lora"):
        method = "LoRA r16 " + ("unmerged" if "adapter" in body else "merged")
    else:
        method = "Delta " + body.split("-")[1] + " " + ("merged" if "merged" in body else "")
    return precision, method.strip(), lr


def aime_style(directory, step):
    rows = [
        json.loads(line) for line in (directory / "eval" / f"step-{step:04d}-aime2025.jsonl").read_text().splitlines()
    ]
    think = sum("<think>" in r["response"] or "</think>" in r["response"] for r in rows) / len(rows)
    trunc = sum(r["status"] == "TRUNCATED" for r in rows) / len(rows)
    return think, trunc


def fmt(r):
    lo, hi = r["ci95_pp"]
    star = "**" if lo > 0 else ""
    return f"{star}{r['delta_pp']:+.2f} [{lo:+.1f}, {hi:+.1f}]{star}"


def main():
    rows = []
    for directory in sorted(RUNS.glob("qwen3-4b-default-*")):
        metrics = directory / "eval_metrics.jsonl"
        if not metrics.exists():
            continue
        precision, method, lr = describe(directory.name)
        for line in metrics.read_text().splitlines():
            record = json.loads(line)
            step = record["step"]
            if step == 0:
                continue
            delta = compare(BASES[precision], directory / "eval", step)
            rows.append((precision, method, float(lr), lr, step, record, delta, aime_style(directory, step)))
    for precision in ("BF16", "FP16"):
        print(f"\n### {precision}\n")
        print(
            "| Method | LR | Step | MATH500 | AIME25 avg | AIME25 pass@16 | MATH500 vs base | AIME25 vs base | AIME think | AIME trunc |"
        )
        print("|---|---|---:|---:|---:|---:|---|---|---:|---:|")
        for _precision, method, _, lr, step, r, d, (think, trunc) in sorted(
            (x for x in rows if x[0] == precision), key=lambda x: (x[1], x[2], x[4])
        ):
            print(
                f"| {method} | {lr} | {step} | {100 * r['math500']['accuracy']:.1f} | {100 * r['aime2025']['accuracy']:.2f} | "
                f"{100 * r['aime2025']['pass@16']:.1f} | {fmt(d['math500'])} | {fmt(d['aime2025'])} | {100 * think:.0f}% | {100 * trunc:.0f}% |"
            )


if __name__ == "__main__":
    main()

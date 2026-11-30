"""Summary tables of the continual-learning sweeps (TRACE and ToolBench / StableToolBench).

Usage: summarize.py [OUT_MD]   (default runs/continual-summary.md)
TRACE (runs/trace-<model>-<method>-lr<LR>/eval/scores.json; base = trace-base-raw-*): after each round the R
matrix, OP and BWT (score_trace.py); the best LR of a model/method is the one with the highest final OP (round 7).
ToolBench (runs/toolbench-<model>-<method>-lr<LR>/eval/round<k>/fac.json): FAC solved rate per test group after
each round; the best LR is the one with the highest final average; forgetting = G1 groups after round 0 minus after
round 2.
"""

import glob
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
TASKS = ["C-STANCE", "FOMC", "MeetingBank", "Py150", "ScienceQA", "NumGLUE-cm", "NumGLUE-ds", "20Minuten"]
GROUPS = ["G1_instruction", "G1_category", "G1_tool", "G2_instruction", "G2_category", "G3_instruction"]
NAME = re.compile(r"(trace|toolbench)-(base-raw|base|instruct)-(lora-r\d+|delta-d[0-9.]+|full)-lr([0-9.e+-]+)$")


def fmt(x):
    return "" if x is None else f"{x:.2f}"


def trace_rows():
    rows = []
    for path in sorted(glob.glob(f"{ROOT}/runs/trace-*/eval/scores.json")):
        m = NAME.match(path.split("/")[-3])
        if not m or m.group(2) == "base":  # chat-template base runs are superseded by base-raw
            continue
        s = json.load(open(path))
        last = max((int(k) for k in s["OP"]), default=None)
        rows.append({"model": m.group(2), "method": m.group(3), "lr": m.group(4), "rounds": last,
                     "OP": s["OP"].get(str(last)), "BWT": s["BWT"].get(str(last)), "R": s["R"].get(str(last), {})})
    return rows


def toolbench_rows():
    rows = []
    for run in sorted(glob.glob(f"{ROOT}/runs/toolbench-*/eval")):
        m = NAME.match(run.split("/")[-2])
        if not m:
            continue
        rounds = {}
        for f in glob.glob(f"{run}/round*/fac.json"):
            k = int(f.split("/")[-2][len("round"):])
            rounds[k] = json.load(open(f))
        if not rounds:
            continue
        last = max(rounds)
        g1 = lambda r: sum(r["groups"][g] for g in GROUPS[:3]) / 3  # noqa: E731
        rows.append({"model": m.group(2), "method": m.group(3), "lr": m.group(4), "rounds": last,
                     "avg": rounds[last]["average"], "groups": rounds[last]["groups"],
                     "init": rounds.get(-1, {}).get("average"),
                     "g1_forget": g1(rounds[0]) - g1(rounds[2]) if 0 in rounds and 2 in rounds else None})
    return rows


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/runs/continual-summary.md"
    lines = ["# Continual learning sweeps", "", "## TRACE (OP / BWT after the last finished round; 7 = all eight tasks)", "",
             "| model | method | LR | rounds | OP | BWT | " + " | ".join(TASKS) + " |",
             "|---|---|---|---:|---:|---:|" + "---:|" * len(TASKS)]
    best = {}
    for r in trace_rows():
        lines.append(f"| {r['model']} | {r['method']} | {r['lr']} | {r['rounds']} | {fmt(r['OP'])} | {fmt(r['BWT'])} | "
                     + " | ".join(fmt(r["R"].get(t)) for t in TASKS) + " |")
        key = (r["model"], r["method"])
        if r["rounds"] == 7 and (key not in best or r["OP"] > best[key]["OP"]):
            best[key] = r
    lines += ["", "Best LR (final OP): " + "; ".join(f"{m} {k}: {r['lr']} (OP {r['OP']:.2f}, BWT {r['BWT']:.2f})"
                                                     for (m, k), r in sorted(best.items())), ""]
    lines += ["## ToolBench -> StableToolBench FAC (solved %, after the last finished round; 2 = G1, G2, G3 learned)", "",
              "| model | method | LR | rounds | avg | " + " | ".join(GROUPS) + " | G1 forgetting (r0 - r2) | init avg |",
              "|---|---|---|---:|---:|" + "---:|" * len(GROUPS) + "---:|---:|"]
    best = {}
    for r in toolbench_rows():
        lines.append(f"| {r['model']} | {r['method']} | {r['lr']} | {r['rounds']} | {fmt(r['avg'])} | "
                     + " | ".join(fmt(r["groups"].get(g)) for g in GROUPS) + f" | {fmt(r['g1_forget'])} | {fmt(r['init'])} |")
        key = (r["model"], r["method"])
        if r["rounds"] == 2 and (key not in best or r["avg"] > best[key]["avg"]):
            best[key] = r
    lines += ["", "Best LR (final average FAC): " + "; ".join(f"{m} {k}: {r['lr']} ({r['avg']:.2f})"
                                                              for (m, k), r in sorted(best.items()))]
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

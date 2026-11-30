"""Forgetting of the newly learned part of each TRACE task, with format separated from ability.

Usage: lenient_forgetting.py RUN [RUN ...]   (runs/<RUN>/eval/round<k>/<task>.jsonl from trace_rounds.sh / trace_seq.sh)
Lenient score (format-free): C-STANCE / FOMC / ScienceQA take an option word forming the whole first line, else the
first option letter written as an option ("B.",
"**B", "Answer: B", ...) or, failing that, the first option word (支持/反对/中立, dovish/hawkish/neutral); NumGLUE takes
the last number (relative error <= 1%); MeetingBank / Py150 keep their official ROUGE-L / edit similarity (already
continuous). Zero-shot = the initial model (round-1). For each task i < 7:
  gained   = lenient score just after learning it - zero-shot lenient score
  ability  = lenient drop  (just learned -> after all 8 tasks)
  format   = official drop - lenient drop
  share    = ability / gained   (share of the newly learned ability that was lost; only when gained >= 10)
Prints a table per run and the mean over tasks with gained >= 10.
"""

import json
import re
import sys

T = ["C-STANCE", "FOMC", "MeetingBank", "Py150", "ScienceQA", "NumGLUE-cm", "NumGLUE-ds"]
WORDS = {"C-STANCE": {"支持": "A", "反对": "B", "中立": "C"}, "FOMC": {"dovish": "A", "hawkish": "B", "neutral": "C"}}


def letter(task, text):
    letters = "ABCDE" if task == "ScienceQA" else "ABC"
    words = {w.lower(): l for w, l in WORDS.get(task, {}).items()}
    first = text.strip().split("\n")[0].strip(" .*:：").lower()
    if first in words:  # e.g. "neutral\nExplanation: A monetary policy ..." (the "A" there is not an option)
        return words[first]
    m = re.search(rf"(?:^|[^A-Za-z])\**([{letters}])(?:[\.\):：\*]|\s|$)", text.strip())
    if m:
        return m.group(1)
    low = text.lower()
    hits = [(low.find(w.lower()), l) for w, l in WORDS.get(task, {}).items() if w.lower() in low]
    return min(hits)[1] if hits else None


def number(text):
    xs = re.findall(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(xs[-1]) if xs else None


def lenient(task, rows, official):
    if task in ("MeetingBank", "Py150"):
        return official
    ok = 0
    for r in rows:
        if task.startswith("NumGLUE"):
            x = number(r["prediction"])
            try:
                y = float(r["answer"])
            except ValueError:
                continue
            ok += x is not None and abs(x - y) <= max(0.01 * abs(y), 1e-6)
        else:
            ok += letter(task, r["prediction"]) == r["answer"].strip()[:1]
    return 100 * ok / len(rows)


def main():
    for run in sys.argv[1:]:
        ev = f"runs/{run}/eval"
        R = json.load(open(f"{ev}/scores.json"))["R"]
        L = {}
        for k in ["-1"] + [str(i) for i in range(8)]:
            L[k] = {t: lenient(t, [json.loads(l) for l in open(f"{ev}/round{k}/{t}.jsonl")], R[k][t])
                    for t in T if t in R.get(k, {})}
        print(f"== {run}")
        print("  task         zero-shot  learned  final | ability drop  format drop  gained  share lost")
        shares = []
        for i, t in enumerate(T):
            z, a, f = L["-1"][t], L[str(i)][t], L["7"][t]
            ab, fmt, g = a - f, (R[str(i)][t] - R["7"][t]) - (a - f), a - z
            share = ab / g if g >= 10 else None
            if share is not None:
                shares.append(share)
            print(f"  {t:11s} {z:9.1f} {a:8.1f} {f:6.1f} | {ab:12.1f} {fmt:12.1f} {g:7.1f}  "
                  + (f"{100 * share:6.1f}%" if share is not None else "     -"))
        print(f"  mean share of newly learned ability lost (gained >= 10): {100 * sum(shares) / len(shares):.1f}% "
              f"over {len(shares)} tasks")


if __name__ == "__main__":
    main()

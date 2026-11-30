"""Score TRACE predictions and report the continual-learning matrix, OP and BWT.

Usage (scoring venv with rouge 1.0.1, fuzzywuzzy, nltk, evaluate):
    score_trace.py EVAL_DIR
EVAL_DIR holds round<k>/<task>.jsonl from generate.py (round-1 = the model before any TRACE training, all tasks).
Writes EVAL_DIR/scores.json: {"R": {round: {task: score}}, "OP": {round: ...}, "BWT": {round: ...}, "detail": ...}.

Metrics are the official ones (BeyonderXX/TRACE metrics.py and evaluations/eval_*.py, copied below with their
quirks: exact string match for accuracy, empty prediction or reference skipped in the numerator but counted in the
denominator; ScienceQA accuracy on the first character), on a 0-100 scale as in the paper's tables:
C-STANCE, FOMC, NumGLUE-cm, NumGLUE-ds accuracy; ScienceQA accuracy; MeetingBank ROUGE-L; Py150 edit similarity
(fuzzywuzzy ratio after literal-token post-processing); 20Minuten SARI (the HF "sari" metric the official code
loads with datasets.load_metric, here through evaluate.load).
OP_t = mean_{i<=t} R[t][i];  BWT_t = (1/t) sum_{i<t} (R[t][i] - R[i][i])  (paper eq. 2; tasks 1-indexed, so the
divisor is the number of tasks seen, t).
"""

import json
import os
import re
import sys

from fuzzywuzzy import fuzz
from rouge import Rouge

TASKS = ["C-STANCE", "FOMC", "MeetingBank", "Py150", "ScienceQA", "NumGLUE-cm", "NumGLUE-ds", "20Minuten"]


def accuracy(predictions, references):
    score = sum(1 for p, r in zip(predictions, references) if p != "" and r != "" and p == r)
    return score / len(predictions)


def rouge_l(predictions, references):
    scores = []
    for p, r in zip(predictions, references):
        if p == "" or r == "":
            continue
        try:
            scores.append(Rouge(metrics=["rouge-l"]).get_scores(p, r, avg=True)["rouge-l"]["f"])
        except ValueError:  # the rouge package raises on hypotheses without words (e.g. punctuation only)
            scores.append(0.0)
    return sum(scores) / len(predictions)


def fuzz_ratio(predictions, references):
    return sum(fuzz.ratio(p, r) for p, r in zip(predictions, references) if p != "" and r != "") / len(predictions)


def py150_post(code):
    code = code.replace("<NUM_LIT>", "0").replace("<STR_LIT>", "").replace("<CHAR_LIT>", "")
    for kind, value in re.findall(r"<(STR|NUM|CHAR)_LIT:(.*?)>", code, re.S):
        code = code.replace(f"<{kind}_LIT:{value}>", value)
    return code


SARI = None


def sari(sources, predictions, references):
    global SARI
    if SARI is None:
        import evaluate

        SARI = evaluate.load("sari")
    return SARI.compute(sources=sources, predictions=predictions, references=[[r] for r in references])["sari"]


def score(task, rows):
    pred = [r["prediction"] for r in rows]
    ref = [r["answer"] for r in rows]
    if task in ("C-STANCE", "FOMC", "NumGLUE-cm", "NumGLUE-ds"):
        return 100 * accuracy(pred, ref)
    if task == "ScienceQA":
        return 100 * accuracy([p[:1] for p in pred], [r[:1] for r in ref])
    if task == "MeetingBank":
        return 100 * rouge_l(pred, ref)
    if task == "Py150":
        return fuzz_ratio([py150_post(p) for p in pred], [py150_post(r) for r in ref])
    if task == "20Minuten":
        # Sources are the prompts (instruction + article), as in the official code.
        sources = [r["source"] for r in rows]
        return sari(sources, pred, ref)
    raise ValueError(task)


def main():
    root = sys.argv[1]
    old = json.load(open(f"{root}/scores.json"))["R"] if os.path.exists(f"{root}/scores.json") else {}
    R = {}
    for name in sorted(os.listdir(root)):
        if not name.startswith("round"):
            continue
        k = name[len("round") :]
        R[k] = {}
        for task in TASKS:
            path = f"{root}/{name}/{task}.jsonl"
            if not os.path.exists(path):
                continue
            if task in old.get(k, {}):
                R[k][task] = old[k][task]
                continue
            rows = [json.loads(line) for line in open(path)]
            R[k][task] = round(score(task, rows), 4)
    OP, BWT = {}, {}
    for k in sorted((int(x) for x in R if int(x) >= 0)):
        seen = TASKS[: k + 1]
        if all(t in R[str(k)] for t in seen):
            OP[k] = round(sum(R[str(k)][t] for t in seen) / len(seen), 4)
            if k and all(TASKS[i] in R.get(str(i), {}) for i in range(k)):
                BWT[k] = round(sum(R[str(k)][TASKS[i]] - R[str(i)][TASKS[i]] for i in range(k)) / (k + 1), 4)
    json.dump({"R": R, "OP": OP, "BWT": BWT}, open(f"{root}/scores.json", "w"), indent=1)
    print(json.dumps({"OP": OP, "BWT": BWT}))


if __name__ == "__main__":
    main()

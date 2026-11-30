"""Re-grade saved math-4 eval responses with the Qwen2.5-Math official grader (parse_ground_truth on the raw examples,
extract_answer on the response, math_equal with a 3 s timeout, as evaluation/evaluate.py).
Run with envs/qwen25math-grader/venv/bin/python. Usage: regrade_qwen.py [RUN_DIR ...] (default: every
runs/eval-math4-* with eval_results.md). Writes RUN_DIR/regrade_qwen.json and RUN_DIR/eval/*.qwen.jsonl, prints a table."""
from pathlib import Path
import glob, json, os, re, sys
ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, f'{ROOT}/envs/qwen25math-grader/repo/evaluation')
from parser import extract_answer, parse_ground_truth  # noqa: E402
from grader import math_equal_process  # noqa: E402
from pebble import ProcessPool  # noqa: E402

SETS = ['amc23', 'minerva_math', 'olympiadbench', 'college_math']
RAW = {s: [json.loads(l) for l in open(f'{ROOT}/data/math-eval-raw/{s}/test.jsonl')] for s in SETS}
KEY = {'amc23': 'id', 'minerva_math': 'idx', 'olympiadbench': 'id', 'college_math': None}


def golds(s, ctx4k):
    """Gold answers in the order of the dataset file the run evaluated (full or *.ctx4k.jsonl)."""
    conv = [json.loads(l) for l in open(f'{ROOT}/data/math-eval/{s}{".ctx4k" if ctx4k else ""}.jsonl')]
    if KEY[s] is None:  # college_math: no id and 36 repeated questions; the converted files keep the raw order, none dropped
        assert len(conv) == len(RAW[s])
        raw = RAW[s]
    else:
        by = {str(r[KEY[s]]): r for r in RAW[s]}
        raw = [by[str(c['metadata'][{'amc23': 'id', 'minerva_math': 'idx', 'olympiadbench': 'id'}[s]])] for c in conv]
    return [parse_ground_truth(dict(r), s)[1] for r in raw]


def grade(d):
    out = {}
    for f in sorted(glob.glob(f'{d}/eval/step-*-*.jsonl')):
        if f.endswith(('.regrade.jsonl', '.qwen.jsonl')):
            continue
        s = re.sub(r'^step-\d+-', '', os.path.basename(f))[:-6]
        rows = [json.loads(l) for l in open(f)]
        ctx4k = 'qwen2.5-math-7b' in d
        g = golds(s, ctx4k)
        preds = [extract_answer(r['response'], s) for r in rows]
        params = [(i, p, g[r['problem_index']]) for i, (p, r) in enumerate(zip(preds, rows))]
        ok = [False] * len(rows)
        with ProcessPool(max_workers=32) as pool:
            fut = pool.map(math_equal_process, params, timeout=3)
            it = fut.result()
            for i in range(len(params)):
                try:
                    ok[i] = bool(next(it))
                except StopIteration:
                    break
                except Exception:
                    ok[i] = False
        with open(f[:-6] + '.qwen.jsonl', 'w') as o:
            for r, p, c in zip(rows, preds, ok):
                o.write(json.dumps({'index': r['index'], 'problem_index': r['problem_index'], 'gold': g[r['problem_index']],
                                    'pred': p, 'orig': r['reward'], 'qwen': int(c), 'status': r['status']}, ensure_ascii=False) + '\n')
        out[s] = dict(n=len(rows), orig=100 * sum(bool(r['reward']) for r in rows) / len(rows), qwen=100 * sum(ok) / len(rows),
                      trunc=100 * sum(r['status'] == 'TRUNCATED' for r in rows) / len(rows))
    json.dump(out, open(f'{d}/regrade_qwen.json', 'w'), indent=1)
    return out


if __name__ == '__main__':
    dirs = sys.argv[1:] or sorted(os.path.dirname(p) for p in glob.glob(f'{ROOT}/runs/eval-math4-*/eval_results.md'))
    print(f"{'run':80s} " + ' '.join(f'{s:>22s}' for s in SETS) + '   (orig -> qwen)')
    for d in dirs:
        r = grade(d)
        print(f'{os.path.basename(d)[11:]:80s} ' + ' '.join(f"{r[s]['orig']:9.1f} -> {r[s]['qwen']:6.1f}" if s in r else f'{"-":>22s}' for s in SETS), flush=True)

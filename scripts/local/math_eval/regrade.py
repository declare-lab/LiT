"""Re-grade saved math-4 eval responses (runs/eval-math4-*/eval/step-*-<set>.jsonl) more leniently than the training grader.
A sample is correct if any of: the original reward; math-verify(gold, last \\boxed{} of the response); both parse to plain
numbers within 1% relative error. Gold cleanup: strip $; College MATH golds with '=' keep the part after the last '=';
leading 'x=' style names are dropped on both sides. Run with envs/mathverify/bin/python.
Usage: regrade.py RUN_DIR [...]  -> RUN_DIR/regrade.json (per set: n, orig, new) and RUN_DIR/eval/*.regrade.jsonl"""
import json, re, sys, glob, os
from math_verify import parse, verify, LatexExtractionConfig, ExprExtractionConfig
from concurrent.futures import ProcessPoolExecutor, TimeoutError as TE

def last_boxed(s):
    i = s.rfind('\\boxed')
    if i < 0: return None
    j = s.find('{', i)
    if j < 0: return None
    d, k = 0, j
    while k < len(s):
        d += {'{': 1, '}': -1}.get(s[k], 0)
        if d == 0: return s[j + 1:k]
        k += 1
    return None

def clean(a, gold):
    a = a.replace('$', '').strip()
    a = re.sub(r'\\(text|mathrm)\{\s*(or|and)\s*\}', ',', a)
    a = re.sub(r'\\[,;!]|\\quad', ' ', a)
    if gold and '=' in a and not re.search(r'[<>]|\\[lg]eq?', a):
        parts = [p.strip() for p in a.split(',')]
        if all('=' in p for p in parts): a = ', '.join(p.split('=')[-1] for p in parts)
        else: a = a.split('=')[-1]
    elif not gold:
        a = re.sub(r'^\s*[A-Za-z]\w*\s*=\s*(?!.*=)', '', a)
    a = re.sub(r'^\\approx\s*', '', a)
    return a.strip()

def num(s):
    s = re.sub(r'\\(text|mathrm)\{[^}]*\}|\\%|%|\^\{?\\circ\}?|\\,|\s', '', s)
    s = s.replace('\\times10^', 'e').replace('\\times 10^', 'e').replace('{', '').replace('}', '')
    try: return float(s)
    except ValueError: return None

def judge(gold, pred):
    if pred is None: return False
    g, p = clean(gold, True), clean(pred, False)
    gn, pn = num(g), num(p)
    if gn is not None and pn is not None:
        return abs(gn - pn) <= 0.01 * max(abs(gn), 1e-12)
    cfg = [LatexExtractionConfig(), ExprExtractionConfig()]
    try:
        return bool(verify(parse('$' + g + '$', extraction_config=cfg), parse('$' + p + '$', extraction_config=cfg)))
    except Exception:
        return False

def one(r):
    return bool(r['reward']) or judge(r['label'], last_boxed(r['response']))

if __name__ == '__main__':
    for d in sys.argv[1:]:
        res = {}
        for f in sorted(glob.glob(f'{d}/eval/step-*-*.jsonl')):
            if f.endswith('.regrade.jsonl'): continue
            name = re.sub(r'^step-\d+-', '', os.path.basename(f))[:-6]
            rows = [json.loads(l) for l in open(f)]
            with ProcessPoolExecutor(32) as ex:
                futs = [ex.submit(one, r) for r in rows]
                ok = []
                for fu, r in zip(futs, rows):
                    try: ok.append(fu.result(timeout=30))
                    except Exception: ok.append(bool(r['reward']))
            with open(f[:-6] + '.regrade.jsonl', 'w') as o:
                for r, c in zip(rows, ok): o.write(json.dumps({'index': r['index'], 'problem_index': r['problem_index'], 'label': r['label'], 'pred': last_boxed(r['response']), 'orig': r['reward'], 'new': int(c), 'status': r['status']}, ensure_ascii=False) + '\n')
            res[name] = dict(n=len(rows), orig=100 * sum(bool(r['reward']) for r in rows) / len(rows), new=100 * sum(ok) / len(rows),
                             trunc=100 * sum(r['status'] == 'TRUNCATED' for r in rows) / len(rows))
        json.dump(res, open(f'{d}/regrade.json', 'w'), indent=1)
        print(d, {k: (round(v['orig'], 1), round(v['new'], 1)) for k, v in res.items()}, flush=True)

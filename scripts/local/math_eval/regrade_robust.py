"""Robust re-grade of saved math-4 eval responses (no GPU).

The training grader (rm_type math) and the Qwen2.5-Math extractor mis-grade answers written as
`\\boxed{x=a \\text{ or } x=b}`, with units (`1.57 \\text{ cm}`), with a left-hand side (`x(t)=...`), as `a\\times10^{b}`,
or as a list in another order. This grader takes the full last \\boxed{} (brace matched), turns `\\text{ or/and }` into
separators, drops unit text and left-hand sides, expands \\pm, splits top-level lists and compares them as unordered sets;
items are equal if their strings match, their numbers agree (relative error <= 1 % or equal after rounding to the
label's significant figures; integer labels must match exactly outside Minerva), or the Qwen2.5-Math `math_equal` says so. A row is correct if the original reward is
positive or this check passes.

Run with envs/qwen25math-grader/venv/bin/python. Usage: regrade_robust.py [RUN_DIR ...] (default: every
runs/eval-math4-* with eval_results.md). Writes RUN_DIR/regrade_robust.json and RUN_DIR/eval/*.robust.jsonl."""
from pathlib import Path
import glob, json, os, re, sys
ROOT = str(Path(__file__).resolve().parents[3])
sys.path.insert(0, f'{ROOT}/envs/qwen25math-grader/repo/evaluation')
from grader import math_equal  # noqa: E402
from pebble import ProcessPool  # noqa: E402

SETS = ['amc23', 'minerva_math', 'olympiadbench', 'college_math']
SUFFIX = ('.regrade.jsonl', '.qwen.jsonl', '.robust.jsonl')


def last_box(r):
    k = r.rfind('\\boxed{')
    if k < 0:
        return None
    i = j = k + 7
    d = 1
    while j < len(r) and d:
        d += r[j] == '{'
        d -= r[j] == '}'
        j += 1
    return r[i:j - 1]


def clean(s):
    s = s.replace('$', '').replace('\\dfrac', '\\frac').replace('\\tfrac', '\\frac')
    s = re.sub(r'\\(left|right|!|,|;|:|quad|qquad|displaystyle)(?![a-zA-Z])', ' ', s).replace('~', ' ')
    s = re.sub(r'\\(?:text|mathrm|textbf)\s*\{[^{}]*\b(?:and|or)\b[^{}]*\}', ' , ', s)  # "\text{ hours and }" -> separator
    s = re.sub(r'\s(?:or|and)\s', ' , ', s)

    def unit(m):  # \text{..} right after a number / closing bracket is a unit; elsewhere keep its content
        before = s[:m.start()].rstrip()
        return '' if before[-1:].isdigit() or before[-1:] in ('}', ')', '%') else ' ' + m.group(1) + ' '
    for _ in range(3):
        s = re.sub(r'\\(?:text|mathrm|textbf)\s*\{([^{}]*)\}(?:\s*\^\s*(?:\{[^{}]*\}|-?\d))?', unit, s)
    s = re.sub(r'\^\s*\{?\s*\\circ\s*\}?|\\degree', '', s)
    s = re.sub(r'\\begin\{(?:bmatrix|array|matrix|vmatrix)\}(?:\{[^{}]*\})?', r'\\begin{pmatrix}', s)
    s = re.sub(r'\\end\{(?:bmatrix|array|matrix|vmatrix)\}', r'\\end{pmatrix}', s)
    return re.sub(r'\s+', '', s).strip('.')


def split_top(s):
    out, d, cur, i = [], 0, '', 0
    while i < len(s):
        c = s[i]
        if c == '\\' and i + 1 < len(s) and s[i + 1] in '{}':
            cur += s[i:i + 2]; i += 2; continue
        if s.startswith('\\begin', i): d += 1
        if s.startswith('\\end', i): d -= 1
        d += c in '([{'
        d -= c in ')]}'
        if c in ',;' and d == 0:
            out.append(cur); cur = ''
        else:
            cur += c
        i += 1
    return [x for x in out + [cur] if x]


def items(s):
    s = clean(s)
    if re.fullmatch(r'-?\d{1,3}(,\d{3})+(\.\d+)?', s):
        s = s.replace(',', '')
    its = split_top(s)
    if len(its) == 1:  # unwrap one outer {..} / \{..\} set
        m = re.fullmatch(r'\\?\{(.*)\\?\}', its[0])
        if m and ',' in m.group(1):
            its = split_top(m.group(1).rstrip('\\'))
    out = []
    for it in its:
        it = re.sub(r'^[A-Za-z]\w{0,8}:', '', it)  # "J:4"
        if '\\pm' in it or '\\mp' in it:
            out += [it.replace('\\pm', '+').replace('\\mp', '-'), it.replace('\\pm', '-').replace('\\mp', '+')]
        else:
            out.append(it)
    return [re.sub(r'^\+', '', x) for x in out]


def rhs(it):
    return it.split('=')[-1] if '=' in it and not re.search(r'\\(ne|le|ge|leq|geq|approx)(?![a-z])|[<>]', it) else it


def num(it):
    t = it.replace('\\cdot', '\\times').replace('\\%', '').replace('%', '')
    m = re.fullmatch(r'(-?[\d.]+)?(?:\\times)?10\^\{?(-?\d+)\}?', t)
    try:
        if m:
            return float(m.group(1) or 1) * 10.0 ** int(m.group(2))
        m = re.fullmatch(r'(-?)\\frac\{(-?[\d.]+)\}\{(-?[\d.]+)\}', t) or re.fullmatch(r'(-?)([\d.]+)/([\d.]+)', t)
        if m:
            return (-1 if m.group(1) else 1) * float(m.group(2)) / float(m.group(3))
        return float(t.replace(',', '')) if re.fullmatch(r'-?[\d.,]+(e-?\d+)?', t) else None
    except (ValueError, ZeroDivisionError):
        return None


LOOSE_INT = False  # Minerva (physics / chemistry numbers): integers also get the 1 % tolerance; elsewhere they must be exact


def num_equal(a, b, gold):
    if a == b:
        return True
    if not LOOSE_INT and re.fullmatch(r'-?[\d,]+', gold):
        return False
    if abs(a - b) <= 0.01 * abs(b):
        return True
    mant = re.sub(r'e-?\d+$', '', gold.replace('-', ''))
    if not re.fullmatch(r'[\d.]+', mant):
        return False
    digits = mant.replace('.', '').lstrip('0')
    n = max(1, len(digits) if '.' in mant else len(digits.rstrip('0')))
    return float(f'{a:.{n}g}') == float(f'{b:.{n}g}')


def item_equal(p, g):
    for a, b in {(p, g), (rhs(p), rhs(g))}:
        if a == b:
            return True
        x, y = num(a), num(b)
        if x is not None and y is not None:
            if num_equal(x, y, b) or ('%' in a) != ('%' in b) and (num_equal(x / 100, y, b) or num_equal(x, y / 100, b)):
                return True
            continue
        try:
            if math_equal(a, b, timeout=False):
                return True
        except Exception:
            pass
    return False


def robust(response, label):
    box = last_box(response)
    if box is None:
        return False, None
    P, G = items(box), items(str(label))
    if not P or not G:
        return False, box
    if len(P) == len(G):
        left = list(P)
        for g in G:
            hit = next((p for p in left if item_equal(p, g)), None)
            if hit is None:
                break
            left.remove(hit)
        else:
            return True, box
    if len(P) > 1 and len(G) > 1:
        return False, box
    return item_equal(clean(box), clean(str(label))), box  # the whole strings (tuples, intervals, matrices)


def job(a):
    global LOOSE_INT
    LOOSE_INT = a[2]
    return robust(a[0], a[1])


def grade(d):
    out = {}
    for f in sorted(glob.glob(f'{d}/eval/step-*-*.jsonl')):
        if f.endswith(SUFFIX):
            continue
        s = re.sub(r'^step-\d+-', '', os.path.basename(f))[:-6]
        rows = [json.loads(l) for l in open(f)]
        res = [(False, None)] * len(rows)
        with ProcessPool(max_workers=48) as pool:
            it = pool.map(job, [(r['response'], r['label'], s == 'minerva_math') for r in rows], timeout=8).result()
            for i in range(len(rows)):
                try:
                    res[i] = next(it)
                except StopIteration:
                    break
                except Exception:
                    res[i] = (False, last_box(rows[i]['response']))
        ok = [bool(r['reward']) or res[i][0] for i, r in enumerate(rows)]
        with open(f[:-6] + '.robust.jsonl', 'w') as o:
            for r, (_, box), c in zip(rows, res, ok):
                o.write(json.dumps({'index': r['index'], 'problem_index': r['problem_index'], 'label': r['label'], 'box': box,
                                    'orig': r['reward'], 'robust': int(c)}, ensure_ascii=False) + '\n')
        out[s] = dict(n=len(rows), orig=100 * sum(bool(r['reward']) for r in rows) / len(rows), robust=100 * sum(ok) / len(rows))
    json.dump(out, open(f'{d}/regrade_robust.json', 'w'), indent=1)
    return out


if __name__ == '__main__':
    dirs = sys.argv[1:] or sorted(os.path.dirname(p) for p in glob.glob(f'{ROOT}/runs/eval-math4-*/eval_results.md'))
    print(f"{'run':80s} " + ' '.join(f'{s:>18s}' for s in SETS) + '   (orig -> robust)')
    for d in dirs:
        r = grade(d)
        print(f'{os.path.basename(d)[11:]:80s} ' + ' '.join(f"{r[s]['orig']:7.1f} -> {r[s]['robust']:5.1f}" if s in r else f'{"-":>18s}' for s in SETS), flush=True)

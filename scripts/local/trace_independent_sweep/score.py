import csv
import json
import sys
from pathlib import Path
from scripts.local.continual.score_trace import score


def main():
    out = Path(sys.argv[1]); data = Path(sys.argv[2]); tasks = sys.argv[3:]
    rows = []; summary = []
    for case in sorted((out / 'evaluation').iterdir()):
        if not case.is_dir(): continue
        if case.name not in ('own', 'all_sum_1.0'): continue
        for task in tasks:
            p = case / f'{task}.jsonl'; nll = case / f'{task}.nll.json'
            assert p.exists() and nll.exists(), (case, task)
            actual = list(map(json.loads, p.open()))
            expected = list(map(json.loads, (data / task / 'test.jsonl').open()))
            assert [(r['index'], r['answer'], r['source']) for r in actual] == [(r['index'], r['answer'], r['messages'][-1]['content']) for r in expected]
            rows.append(dict(case=case.name, task=task, score=score(task, actual), **json.loads(nll.read_text())))
        selected = [r for r in rows if r['case'] == case.name]
        summary.append(dict(case=case.name, tasks=len(selected), average_score=sum(r['score'] for r in selected)/len(selected), average_content_nll=sum(r['content_nll'] for r in selected)/len(selected)))
    for name, records in [('results.csv', rows), ('summary.csv', summary)]:
        p = out / name; tmp = p.with_suffix('.tmp')
        with tmp.open('w', newline='', encoding='utf-8-sig') as f:
            w = csv.DictWriter(f, fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
        tmp.replace(p)
    p = out / 'scores.json'; tmp = p.with_suffix('.tmp')
    tmp.write_text(json.dumps(dict(rows=rows, summary=summary), indent=2)+'\n'); tmp.replace(p)


if __name__ == '__main__': main()

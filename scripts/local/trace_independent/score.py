import csv,json,sys
from pathlib import Path
from scripts.local.continual.score_trace import score

def main():
    out=Path(sys.argv[1]);plan=json.loads((out/'plan.json').read_text());tasks=plan['jobs'][0]['tasks'];rows=[]
    for method in ['base','lora','delta']:
        parent=out/'evaluation'/method
        if not parent.exists():continue
        for case in sorted(parent.iterdir()):
            if not case.is_dir():continue
            for task in tasks:
                p=case/f'{task}.jsonl';nll=case/f'{task}.nll.json'
                if not p.exists() or not nll.exists():continue
                actual=list(map(json.loads,p.open()));expected=list(map(json.loads,(Path(plan['jobs'][0]['data'])/task/'test.jsonl').open()))
                assert [(r['index'],r['answer'],r['source']) for r in actual]==[(r['index'],r['answer'],r['messages'][-1]['content']) for r in expected]
                val=score(task,actual);metrics=json.loads(nll.read_text())
                rows.append(dict(method=method,case=case.name,task=task,score=val,**metrics))
    reference={(r['method'],r['task']):r for r in rows if r['case']=='own'}
    for r in rows:
        own=reference.get((r['method'],r['task']))
        r['score_drop_pp']=own['score']-r['score'] if own else None
        r['content_nll_increase']=r['content_nll']-own['content_nll'] if own else None
    summary=[]
    for method,case in sorted({(r['method'],r['case']) for r in rows}):
        cells=[r for r in rows if (r['method'],r['case'])==(method,case)]
        if len(cells)==8:
            summary.append(dict(method=method,case=case,average_score=sum(r['score'] for r in cells)/8,
                average_content_nll=sum(r['content_nll'] for r in cells)/8,
                average_score_drop=sum(r['score_drop_pp'] for r in cells)/8 if method!='base' else None,
                average_content_nll_increase=sum(r['content_nll_increase'] for r in cells)/8 if method!='base' else None))
    for filename,records in [('results.csv',rows),('summary.csv',summary)]:
        if not records:continue
        p=out/filename;tmp=p.with_suffix('.tmp')
        with tmp.open('w',newline='',encoding='utf-8-sig') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
        tmp.replace(p)
    (out/'results.json').write_text(json.dumps(dict(rows=rows,summary=summary),indent=2)+'\n')

if __name__=='__main__':main()

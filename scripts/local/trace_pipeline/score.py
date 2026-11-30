"""Score a complete TRACE split without using test metrics for LR selection."""
import sys
from pathlib import Path
from scripts.local.trace_pipeline.common import read, rows, write
from scripts.local.continual.score_trace import score

def main():
    out, data, *tasks = sys.argv[1:]; out, data = Path(out), Path(data)
    records=[]
    for task in tasks:
        actual, expected = rows(out/f'{task}.jsonl'), rows(data/task/'test.jsonl')
        assert [(r['index'],r['answer'],r['source']) for r in actual] == [(r['index'],r['answer'],r['messages'][-1]['content']) for r in expected]
        nll=out/f'{task}.nll.json'
        records.append(dict(task=task, score=score(task, actual), **(read(nll) if nll.exists() else {})))
    result=dict(rows=records, average_score=sum(r['score'] for r in records)/len(records))
    if all('content_nll' in r for r in records): result['average_content_nll']=sum(r['content_nll'] for r in records)/len(records)
    write(out/'scores.json',result)

if __name__=='__main__': main()

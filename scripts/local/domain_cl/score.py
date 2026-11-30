"""Frozen task scorers and paired, self-relative forgetting (negative drop = gain)."""
import csv
import importlib.util
import json
import re
import sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'envs/qwen25math-grader/repo/evaluation'))
from parser import extract_answer
from grader import math_equal_process
from pebble import ProcessPool

def write(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');tmp.replace(path)
def load_finqa():
    import ast
    import types
    p=ROOT/'data/raw/domain-cl-20261118/finqa/official_evaluate.py'
    tree=ast.parse(p.read_text())
    names={'str_to_num','process_row','eval_program','program_tokenization'}
    nodes=[n for n in tree.body if (isinstance(n,ast.FunctionDef) and n.name in names)
           or (isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='all_ops' for t in n.targets))]
    assert len(nodes)==5
    module=types.SimpleNamespace()
    exec(compile(ast.Module(body=nodes,type_ignores=[]),str(p),'exec'),module.__dict__)
    return module

def finqa_grade(r,official):
    text=r['prediction'].strip()
    # Parse only the leading program; never run arbitrary generated Python.
    text=re.sub(r'^```(?:\w+)?\s*','',text)
    ops=r'(?:add|subtract|multiply|divide|exp|greater|table_sum|table_average|table_max|table_min)'
    matched=re.match(rf'\s*({ops}\([^()]*\)(?:\s*,\s*{ops}\([^()]*\))*)',text)
    if not matched:return dict(correct=False,invalid=True,extracted=None)
    text=matched[1]
    calls=[]
    for op,inner in re.findall(rf'({ops})\(([^()]*)\)',text):
        args=inner.split(', ') if ', ' in inner else inner.split(',')
        if len(args)!=2:return dict(correct=False,invalid=True,extracted=text)
        calls.append(f'{op}({args[0].strip()}, {args[1].strip()})')
    program=', '.join(calls)
    invalid,value=official.eval_program(official.program_tokenization(program),r['table'])
    return dict(correct=not bool(invalid) and value==r['exe_answer'],invalid=bool(invalid),extracted=program,executed=value)

def main():
    seq=Path(sys.argv[1]);k=int(sys.argv[2]);plan=json.loads((seq/'plan.json').read_text());out=seq/'eval'/f'round{k}'
    tasks=plan['tasks'] if k<0 else plan['tasks'][:k+1];summary={};official=load_finqa()
    for t in tasks:
        rows=[]
        for s in range(4):rows.extend(json.loads(l) for l in (out/f'{t}.shard{s}.jsonl').read_text().splitlines())
        rows.sort(key=lambda r:r['index'])
        expected=[json.loads(l) for l in (Path(plan['data'])/t/'test.jsonl').read_text().splitlines()]
        assert len(rows)==500 and [r['index'] for r in rows]==list(range(500))
        for r,e in zip(rows,expected,strict=True):
            assert all(r[f]==e[f] for f in ['index','source_id','messages','answer'])
        if t in ['CaseHOLD','MedQA']:
            for r in rows:
                pred=r['prediction'].strip();r.update(correct=pred==r['answer'],invalid=pred not in ('ABCDE' if t=='CaseHOLD' else 'ABCD') or len(pred)!=1,extracted=pred)
        elif t=='FinQA':
            for r in rows:r.update(finqa_grade(r,official))
        else:
            params=[]
            for r in rows:
                p=extract_answer(r['prediction'],'math');g=extract_answer(r['answer'],'math')
                r.update(extracted=p,gold_extracted=g,correct=False,invalid=not bool(p));params.append((r['index'],p,g))
            with ProcessPool(max_workers=8) as pool:
                it=pool.map(math_equal_process,params,timeout=3).result()
                for r in rows:
                    try:r['correct']=bool(next(it))
                    except StopIteration:raise RuntimeError('Missing math grading result')
                    except Exception as e:r['grading_error']=type(e).__name__
        tmp=out/f'{t}.tmp'
        with tmp.open('w') as f:
            for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
        tmp.replace(out/f'{t}.jsonl')
        summary[t]=dict(n=500,correct=sum(r['correct'] for r in rows),accuracy=100*sum(r['correct'] for r in rows)/500,
           invalid=sum(r['invalid'] for r in rows),truncated=sum(r.get('generation_meta',{}).get('finish_reason',{}).get('type')=='length' for r in rows))
    write(out/'scores.json',summary)
    history={}
    for stage in range(-1,k+1):
        p=seq/'eval'/f'round{stage}'/'scores.json'
        if p.exists():history[str(stage)]=json.loads(p.read_text())
    write(seq/'eval'/'scores.json',history)
    records=[]
    for stage,results in history.items():
        stage=int(stage)
        for t,metrics in results.items():
            j=plan['tasks'].index(t);rec=dict(model=Path(plan['model']).name,method=plan['method'],stage=stage,task=t,**metrics)
            if stage>=j and str(j) in history:
                initial=history[str(j)][t]['accuracy'];drop=initial-metrics['accuracy']
                a=[json.loads(l) for l in (seq/'eval'/f'round{j}'/f'{t}.jsonl').read_text().splitlines()]
                b=[json.loads(l) for l in (seq/'eval'/f'round{stage}'/f'{t}.jsonl').read_text().splitlines()]
                lost=sum(x['correct'] and not y['correct'] for x,y in zip(a,b,strict=True));gained=sum(not x['correct'] and y['correct'] for x,y in zip(a,b,strict=True));n0=sum(x['correct'] for x in a)
                rec.update(immediate_accuracy=initial,drop_pp=drop,relative_drop_pct=100*drop/initial if initial else None,
                    lost=lost,gained=gained,lost_fraction_pct=100*lost/n0 if n0 else None,
                    gained_fraction_pct=100*gained/(500-n0) if n0<500 else None)
            records.append(rec)
    fields=['model','method','stage','task','n','correct','accuracy','invalid','truncated','immediate_accuracy','drop_pp','relative_drop_pct','lost','gained','lost_fraction_pct','gained_fraction_pct']
    tmp=seq/'results.tmp'
    with tmp.open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(records)
    tmp.replace(seq/'results.csv')
    write(out/'complete.json',dict(round=k,tasks=tasks,n_per_task=500,scoring_complete=True))
if __name__=='__main__':main()

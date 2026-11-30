"""Complete the missing single-task test evaluations for selected merge runs."""
import concurrent.futures
import fcntl
import hashlib
import os
from pathlib import Path
import queue
import shutil
import time
import traceback

from scripts.local.trace_pipeline.common import ROOT, PY, SCORE_PY, TASKS, env, idle, read, run, write

OUT = ROOT / 'runs/trace-single-merge-tables-20261123'
PIPE = ROOT / 'runs/trace-4b-9b-seven-lr-pipeline-20261121'

def export(allow_missing=False):
    lines = ['TRACE single-task and merged test results', '',
             'Learning rates selected by merged-model clean validation scores. '
             'Single-task means each independently trained checkpoint evaluated on its own task. '
             'Average NLL is the unweighted mean of eight task answer-content NLLs (excluding EOS).', '']
    all_rows = []
    for model in ['4b','9b']:
        records = {}
        for method in ['lora','delta']:
            choice = read(PIPE/'selection'/f'{model}-{method}-independent.json')['selected']
            merged = read(PIPE/'general'/model/method/'independent/trace_test/scores.json')
            singles = []
            for k,task in enumerate(TASKS):
                p=OUT/model/method/f'round{k}'/'scores.json'
                if p.exists():
                    s=read(p)['rows']; assert len(s)==1 and s[0]['task']==task
                    singles.append(s[0])
                else:
                    assert allow_missing,p
                    singles.append(None)
            records[method] = dict(lr=choice['lr'],single=singles,merged=merged)
        lines += [f'**Qwen {model.upper()}**', '',
                  f'LoRA LR `{records["lora"]["lr"]}`; LiT LR `{records["delta"]["lr"]}`.', '',
                  '| Task | LoRA Single-task | LoRA Merged | LiT Single-task | LiT Merged |',
                  '|---|---:|---:|---:|---:|']
        for k,task in enumerate(TASKS):
            vals=[]
            for method in ['lora','delta']:
                s=records[method]['single'][k]
                m=records[method]['merged']['rows'][k]; assert m['task']==task
                vals += ['—' if s is None else f'{s["score"]:.2f}',f'{m["score"]:.2f}']
                all_rows.append(dict(model=model,method=method,lr=records[method]['lr'],task=task,single=s,merged=m))
            lines.append('| '+task+' | '+' | '.join(vals)+' |')
        for label,key,digits in [('Average ↑','score',2),('Average NLL ↓','content_nll',3)]:
            vals=[]
            for method in ['lora','delta']:
                r=records[method]; m=sum(x[key] for x in r['merged']['rows'])/8
                if all(x is not None for x in r['single']):
                    s=sum(x[key] for x in r['single'])/8;d=m-s
                    vals += [f'{s:.{digits}f}',f'{m:.{digits}f} ({"↑" if d>=0 else "↓"} {abs(d):.{digits}f})']
                else: vals += ['—',f'{m:.{digits}f}']
            lines.append('| **'+label+'** | '+' | '.join(vals)+' |')
        lines.append('')
    (OUT/'tables.md').write_text('\n'.join(lines)+'\n')
    write(OUT/'table_data.json',all_rows)

def main():
    OUT.mkdir(exist_ok=True)
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        jobs=queue.Queue(); specs=[]
        for k in [4,2,7,3,0,1,5,6]:
            for model in ['4b','9b']:
                for method in ['lora','delta']:
                    choice=read(PIPE/'selection'/f'{model}-{method}-independent.json')['selected']
                    spec=dict(model=model,method=method,round=k,task=TASKS[k],choice=choice)
                    specs.append(spec)
                    if not (OUT/model/method/f'round{k}'/'complete.json').exists():jobs.put(spec)
        write(OUT/'plan.json',dict(jobs=specs,seed=42,full_test=True,train=False,merge_scale=1))
        export(allow_missing=True)
        claims=ROOT/'runs/toolbench-sweep'; owned=[]
        assert all(idle(g) and not (claims/f'claim{g}').exists() for g in range(8))
        def worker(gpu):
            while True:
                try: j=jobs.get_nowait()
                except queue.Empty:return
                out=OUT/j['model']/j['method']/f'round{j["round"]}';out.mkdir(parents=True,exist_ok=True)
                seq=Path(j['choice']['sequence']); source=seq.parent/f'{seq.name}-round{j["round"]}'
                scratch=Path('/tmp')/OUT.name/f'gpu{gpu}'
                try:
                    if scratch.exists():shutil.rmtree(scratch)
                    write(out/'status.json',dict(phase='restoring',gpu=gpu,utc=time.time()))
                    run([PY,'-m','scripts.local.trace_pipeline.artifacts','restore',source,scratch],out/'restore.log',env(),timeout=3600)
                    kind='hf_lora' if j['method']=='lora' else 'hf_delta'
                    shutil.copy2(source/kind/'verification.json',out/'restore_verified.json')
                    data=read(seq/'plan.json')['data']
                    write(out/'status.json',dict(phase='evaluating',gpu=gpu,utc=time.time()))
                    run([PY,'-m','scripts.local.trace_pipeline.evaluate',scratch,out,data,gpu,j['task']],out/'evaluate.log',env(gpu,TRACE_EVAL_MEMORY_FRACTION='.75'),timeout=7200)
                    run([SCORE_PY,'-m','scripts.local.trace_pipeline.score',out,data,j['task']],out/'score.log',env(),timeout=1800)
                    s=read(out/'scores.json')['rows'];assert len(s)==1 and s[0]['task']==j['task'] and 'content_nll' in s[0]
                    write(out/'complete.json',dict(source=str(source),selection=j['choice'],task=j['task'],utc=time.time()))
                    write(out/'status.json',dict(phase='completed',gpu=gpu,utc=time.time()))
                except BaseException:
                    write(out/'failed.json',dict(traceback=traceback.format_exc(),utc=time.time()))
                    raise
                finally:
                    if scratch.exists():shutil.rmtree(scratch)
                    jobs.task_done()
        try:
            for gpu in range(8):
                c=claims/f'claim{gpu}';c.mkdir();owned.append((gpu,c))
                write(c/'single_merge_owner.json',dict(queue=str(OUT),pid=os.getpid()))
            write(OUT/'launched.json',dict(pid=os.getpid(),utc=time.time()))
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                futures=[pool.submit(worker,g) for g in range(8)]
                while not all(f.done() for f in futures):
                    write(OUT/'status.json',dict(phase='running',completed=len(list(OUT.glob('*/*/round*/complete.json'))),total=32,utc=time.time()))
                    export(allow_missing=True)
                    time.sleep(5)
                for f in futures:f.result()
            export()
            write(OUT/'complete.json',dict(evaluations=32,table=str(OUT/'tables.md'),utc=time.time()))
            write(OUT/'status.json',dict(phase='completed',completed=32,total=32,utc=time.time()))
        finally:
            for gpu,c in owned:
                p=c/'single_merge_owner.json'
                if idle(gpu) and p.exists() and read(p)['pid']==os.getpid():p.unlink();c.rmdir()

if __name__=='__main__':
    try:main()
    except BaseException:
        write(OUT/'failed.json',dict(traceback=traceback.format_exc(),utc=time.time()))
        raise

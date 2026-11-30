"""Reserve idle GPUs after the seed sweep; require all GPU smokes before full runs."""
import csv
import fcntl
import hashlib
import sys
import time
import traceback
from pathlib import Path
from scripts.local.trace_pipeline.common import *

def verify(out):
    for filename in ['code_sha256.json','data_sha256.json']:
        for p,h in read(out/filename).items():
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h, f'Fingerprint changed: {p}'

def summarize(out):
    records=[read(p) for p in sorted((out/'general').glob('*/*/*/metrics.json'))]
    if records:
        with (out/'benchmark_results.csv').open('w',newline='') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0])); w.writeheader(); w.writerows(records)
    final=[]
    for p in sorted((out/'selection').glob('*.json')):
        selected=read(p)['selected']; seq=Path(selected['sequence']); plan=read(seq/'plan.json')
        row=dict(model=plan['name'],method=plan['method'],protocol=plan['protocol'],lr=selected['lr'],
                 validation_score=selected['average_score'])
        if plan['protocol']=='sequential':
            score=read(seq/'eval/scores.json'); row.update(score['final_scores'],OP=score['OP'],BWT=score['BWT'])
        else:
            key=next(k for k,s in read(out/'plan.json')['models'].items() if s['name']==plan['name'])
            test=out/'general'/key/plan['method']/'independent/trace_test/scores.json'
            if test.exists():
                score=read(test); row.update({r['task']:r['score'] for r in score['rows']},OP=score['average_score'])
        final.append(row)
    write(out/'selected_results.json',final)
    candidates=[]
    for p in sorted((out/'candidates').glob('*/*/*/*/complete.json')):
        item=read(p); seq=Path(item['sequence']); plan=read(seq/'plan.json')
        row=dict(model=plan['name'],method=plan['method'],protocol=plan['protocol'],lr=item['lr'],
                 validation_score=item['average_score'],validation_content_nll=item['average_content_nll'])
        if plan['protocol']=='sequential':
            s=read(seq/'eval/scores.json'); row.update(s['final_scores'],OP=s['OP'],BWT=s['BWT'])
        candidates.append(row)
    for filename,records in [('learning_rate_results.csv',candidates),('selected_results.csv',final)]:
        if records:
            fields=list(dict.fromkeys(k for r in records for k in r))
            target=out/filename; tmp=target.with_suffix('.tmp')
            with tmp.open('w',newline='') as f:
                w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(records)
            tmp.replace(target)

def pair(out,key,kind):
    children=[]
    try:
        for method in ['lora','delta']:
            log=out/f'{key}-{method}.{kind}.log'
            p=start([PY,'-m',MODULE+'.worker',out,key,method,kind],log,env())
            children.append((method,p))
        write(out/'workers.json',dict(model=key,kind=kind,pids={m:p.pid for m,p in children}))
        while any(p.poll() is None for _,p in children):
            states={m:p.poll() for m,p in children}
            if any(rc not in [None,0] for rc in states.values()):
                raise RuntimeError(f'{key} {kind} failed: {states}; inspect lane logs')
            write(out/'status.json',dict(phase=kind,model=key,workers=states,utc=time.time()))
            summarize(out); time.sleep(10)
        assert all(p.returncode==0 for _,p in children)
    finally:
        for _,p in children:
            if p.poll() is None: stop(p)

def main(out):
    with (out/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (out/'complete.json').exists(): return
        assert read(out/'cpu_preflight.json')['passed']
        if (out/'failed.json').exists():
            (out/'failed.json').rename(out/f'failure_before_resume_{int(time.time())}.json')
        (out/'queue.pid').write_text(str(os.getpid())+'\n')
        verify(out); plan=read(out/'plan.json'); prior=Path(plan['prior_queue'])
        claims=ROOT/'runs/toolbench-sweep'; claims.mkdir(exist_ok=True)
        while not (prior/'complete.json').exists() or not all(idle(g) and not (claims/f'claim{g}').exists() for g in range(8)):
            write(out/'status.json',dict(phase='waiting_for_seed_sweep_and_idle_gpus',prior_queue=str(prior),
                  prior_failed=(prior/'failed.json').exists(),gpu_smoke='pending',utc=time.time()))
            time.sleep(15)
        owned=[]
        try:
            for g in range(8):
                c=claims/f'claim{g}'; c.mkdir(); owned.append(c)
                write(c/'trace_pipeline_owner.json',dict(queue=str(out),pid=os.getpid(),gpu=g))
            assert all(idle(g) for g in range(8))
            verify(out)
            for key in ['4b','9b']: pair(out,key,'smoke')
            assert all(read(out/'smoke'/f'{k}-{m}.complete.json')['passed'] for k in ['4b','9b'] for m in ['lora','delta'])
            write(out/'gpu_preflight.json',dict(passed=True,models=['4b','9b'],methods=['lora','delta'],
                  checks=['two-task independent restore/resample','two-task persistent optimizer reset',
                          'HF archival and reconstruction','TRACE generation and every task scorer','IFEval','HumanEval',
                          'MMLU 5-shot and 0-shot','AdvBench and HarmBench judging','SimpleQA native NLL and A-to-B transition'],utc=time.time()))
            for key in ['4b','9b']: pair(out,key,'full')
            assert all((out/f'{k}-{m}.complete.json').exists() for k in ['4b','9b'] for m in ['lora','delta'])
            summarize(out)
            write(out/'complete.json',dict(training_sequences=56,selected_checkpoints=8,forgetting_sequences=4,utc=time.time()))
            write(out/'status.json',dict(phase='completed',utc=time.time()))
        finally:
            for c in owned:
                g=int(c.name.removeprefix('claim')); owner=c/'trace_pipeline_owner.json'
                if idle(g) and owner.exists() and read(owner)['queue']==str(out): owner.unlink(); c.rmdir()

if __name__=='__main__':
    out=Path(sys.argv[1]).resolve()
    try: main(out)
    except BaseException:
        failure=dict(phase='failed',traceback=traceback.format_exc(),utc=time.time())
        write(out/'failed.json',failure); write(out/'status.json',failure); raise

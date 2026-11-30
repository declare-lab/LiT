"""Complete paired single/merged TEST scores for every already-trained 4B LR."""
import csv
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import threading
import time
import traceback
from scripts.local.tools import trace_4b_single_validation as base
from scripts.local.trace_pipeline.common import ROOT,PY,SCORE_PY,TASKS,env,read,run,write

PREVIOUS=base.OUT
OUT=ROOT/'runs/trace-4b-all-lr-single-merge-test-20261124'
SCRATCH=Path('/tmp')/OUT.name
base.OUT=OUT;base.SCRATCH=SCRATCH
LOCKS={(m,lr):threading.Lock() for m in base.METHODS for lr in base.RATES}
original_evaluate=base.evaluate_job


def evaluate(job,gpu):
    if job['kind']=='single':return original_evaluate(job,gpu)
    m,lr=job['method'],job['lr'];model=SCRATCH/f'merged_{m}_{lr}';d=base.dest(job)
    if (d/'complete.json').exists():return
    try:
        with LOCKS[m,lr]:
            if not (model/'restored.json').exists():
                if model.exists():shutil.rmtree(model)
                seq=Path(base.spec(m,lr)['sequence'])
                write(d/'status.json',dict(phase='restoring_merged',gpu=gpu))
                run([PY,'-m','scripts.local.trace_pipeline.build_merge',seq,model,1.0,*range(8)],OUT/'restore'/f'{m}_{lr}.log',env(),timeout=7200)
                proof=read(model/'merge_audit.json')
                assert proof['tensor_sha256']==read(seq/'merge_audit.json')['tensor_sha256']
                write(OUT/'restore'/f'{m}_{lr}.verified.json',proof)
                write(model/'restored.json',dict(source=str(seq),scale=1))
        data=read(OUT/'plan.json')['test_data']
        write(d/'status.json',dict(phase='evaluating',gpu=gpu))
        run([PY,'-m','scripts.local.trace_pipeline.evaluate',model,d,data,gpu,job['task']],d/'evaluate.log',env(gpu,TRACE_EVAL_MEMORY_FRACTION='.75'),timeout=7200)
        run([SCORE_PY,'-m','scripts.local.trace_pipeline.score',d,data,job['task']],d/'score.log',env(),timeout=1800)
        rows=read(d/'scores.json')['rows'];assert len(rows)==1 and rows[0]['task']==job['task'] and 'content_nll' in rows[0]
        write(d/'complete.json',dict(job=job,gpu=gpu,source=base.spec(m,lr),utc=time.time()))
        write(d/'status.json',dict(phase='completed',gpu=gpu))
    except BaseException:
        write(d/'failed.json',dict(traceback=traceback.format_exc()));raise


base.evaluate_job=evaluate


def prepare():
    p=read(PREVIOUS/'plan.json');p.update(test_jobs=224,train=False,validation_reused_from=str(PREVIOUS),criterion='Keep the existing single-task clean validation ranking; these test results do not change LR selection.')
    write(OUT/'plan.json',p)
    jobs=[dict(split='test',method=m,lr=lr,kind=kind,task=t) for kind in ['single','merged'] for lr in ['5e-4','1e-3','1e-4','2e-4','3e-5','5e-5','2e-3'] for m in base.METHODS for t in TASKS]
    for j in jobs:
        d=base.dest(j)
        if (d/'complete.json').exists():continue
        prior=PREVIOUS/j['split']/j['method']/j['lr']/j['kind']/j['task']
        if (prior/'complete.json').exists():
            write(d/'scores.json',read(prior/'scores.json'))
            write(d/'complete.json',dict(job=j,reused_from=str(prior),source_sha256=hashlib.sha256((prior/'scores.json').read_bytes()).hexdigest()))
        else:base.reuse(j)
    reused=sum((base.dest(j)/'complete.json').exists() for j in jobs)
    write(OUT/'job_counts.json',dict(total=len(jobs),reused=reused,new=len(jobs)-reused))
    export()
    return jobs


def export():
    val={(r['method'],r['lr']):float(r['validation_score']) for r in csv.DictReader((PREVIOUS/'single_validation_scores.csv').open())}
    summary=[];details=[]
    for m in base.METHODS:
        for lr in base.RATES:
            r=dict(method=m,lr=lr,single_validation_score=val[m,lr])
            for kind in ['single','merged']:
                rows=[]
                for task in TASKS:
                    d=base.dest(dict(split='test',method=m,lr=lr,kind=kind,task=task))
                    if (d/'complete.json').exists():
                        row=read(d/'scores.json')['rows'][0];assert row['task']==task
                        rows.append(row);details.append(dict(method=m,lr=lr,kind=kind,**row))
                r[kind+'_test_score']=sum(x['score'] for x in rows)/8 if len(rows)==8 else None
                r[kind+'_completed_tasks']=len(rows)
            summary.append(r)
    write(OUT/'results.json',dict(summary=summary,rows=details,validation_tasks=7,test_tasks=8,merge_scale=1))
    with (OUT/'summary.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(summary[0]));w.writeheader();w.writerows(summary)
    return summary


def main():
    OUT.mkdir(exist_ok=True);SCRATCH.mkdir(exist_ok=True)
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'complete.json').exists():return
        jobs=prepare();write(OUT/'launched.json',dict(pid=os.getpid(),utc=time.time()))
        stop=threading.Event()
        def update():
            while not stop.wait(15):export()
        thread=threading.Thread(target=update,daemon=True);thread.start()
        try:base.execute(jobs,'all_learning_rate_test')
        finally:stop.set();thread.join()
        rows=export();assert all(r['single_test_score'] is not None and r['merged_test_score'] is not None for r in rows)
        write(OUT/'complete.json',dict(summary=rows,test_jobs=224,utc=time.time()))
        write(OUT/'status.json',dict(phase='completed',utc=time.time()))
        for model in SCRATCH.glob('merged_*'):
            if model.is_dir():shutil.rmtree(model)

if __name__=='__main__':
    try:main()
    except BaseException:
        write(OUT/'failed.json',dict(traceback=traceback.format_exc()))
        write(OUT/'status.json',dict(phase='failed',utc=time.time()));raise

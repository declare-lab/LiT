"""Select 4B independent LR by single-task CLEAN validation, then paired test."""
import concurrent.futures
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import queue
import shutil
import threading
import time
import traceback
from scripts.local.trace_pipeline.common import ROOT,PY,SCORE_PY,TASKS,env,idle,read,run,write

OUT=ROOT/'runs/trace-4b-single-validation-selection-20261124'
PIPE=ROOT/'runs/trace-4b-9b-seven-lr-pipeline-20261121'
SCRATCH=Path('/tmp')/OUT.name
RATES=['3e-5','5e-5','1e-4','2e-4','5e-4','1e-3','2e-3']
METHODS=['lora','delta']


def spec(method,lr):return read(PIPE/'candidates/4b/independent'/method/lr/'complete.json')

def plan():
    source=read(PIPE/'plan.json');tasks=source['selection_tasks'];model=source['models']['4b']
    assert set(tasks)==set(TASKS)-{'FOMC'}
    hashes={};sources=[]
    for task in tasks:
        p=Path(model['validation'])/task/'test.jsonl'
        hashes[str(p)]=hashlib.sha256(p.read_bytes()).hexdigest()
        assert len(p.read_text().splitlines())>0
    for method in METHODS:
        for lr in RATES:
            choice=spec(method,lr);seq=Path(choice['sequence']);p=read(seq/'plan.json')
            assert p['method']==method and p['lr']==lr and p['protocol']=='independent' and not p['smoke_only']
            assert p['seed']==42 and p['data']==model['data']
            for k in range(8):
                folder=seq.parent/f'{seq.name}-round{k}'
                assert (folder/'training_complete.json').exists()
                assert (folder/('hf_lora' if method=='lora' else 'hf_delta')/'meta.json').exists()
            sources.append(choice)
    result=dict(model='Qwen3-4B-Base',methods=METHODS,rates=RATES,selection_tasks=tasks,validation=model['validation'],
        test_data=model['data'],validation_sha256=hashes,sources=sources,train=False,merge_scale=1,seed=42,
        criterion='Maximize unweighted mean of own-task official scores over seven clean validation tasks. Ties: lower mean content NLL, then lower LR. Do not use merged or test score for LR selection.',validation_jobs=98)
    write(OUT/'plan.json',result);return result


def dest(job):return OUT/job['split']/job['method']/job['lr']/job['kind']/job['task']


def evaluate_job(job,gpu):
    d=dest(job);d.mkdir(parents=True,exist_ok=True)
    if (d/'complete.json').exists():return
    choice=spec(job['method'],job['lr']);seq=Path(choice['sequence']);k=TASKS.index(job['task'])
    model=SCRATCH/f'gpu{gpu}'
    owns_model=job['kind']=='single'
    try:
        if owns_model:
            if model.exists():shutil.rmtree(model)
            source=seq.parent/f'{seq.name}-round{k}'
            write(d/'status.json',dict(phase='restoring',gpu=gpu,source=str(source)))
            run([PY,'-m','scripts.local.trace_pipeline.artifacts','restore',source,model],d/'restore.log',env(),timeout=3600)
            kind='hf_lora' if job['method']=='lora' else 'hf_delta'
            proof=read(source/kind/'verification.json');assert proof['status']=='verified'
            write(d/'restore_verified.json',proof)
        else:model=SCRATCH/f"merged_{job['method']}"
        write(d/'status.json',dict(phase='evaluating',gpu=gpu))
        data=read(OUT/'plan.json')['validation' if job['split']=='validation' else 'test_data']
        run([PY,'-m','scripts.local.trace_pipeline.evaluate',model,d,data,gpu,job['task']],d/'evaluate.log',env(gpu,TRACE_EVAL_MEMORY_FRACTION='.75'),timeout=7200)
        run([SCORE_PY,'-m','scripts.local.trace_pipeline.score',d,data,job['task']],d/'score.log',env(),timeout=1800)
        rows=read(d/'scores.json')['rows'];assert len(rows)==1 and rows[0]['task']==job['task'] and 'content_nll' in rows[0]
        write(d/'complete.json',dict(job=job,gpu=gpu,source=choice,utc=time.time()))
        write(d/'status.json',dict(phase='completed',gpu=gpu))
    except BaseException:
        write(d/'failed.json',dict(traceback=traceback.format_exc()));raise
    finally:
        if owns_model and model.exists():shutil.rmtree(model)


def execute(jobs,phase):
    q=queue.Queue();stop=threading.Event()
    for job in jobs:
        if not (dest(job)/'complete.json').exists():q.put(job)
    def worker(gpu):
        claim=ROOT/f'runs/toolbench-sweep/claim{gpu}';owned=False
        try:
            while not q.empty() and not stop.is_set():
                if not owned:
                    if not idle(gpu):time.sleep(5);continue
                    try:claim.mkdir()
                    except FileExistsError:time.sleep(5);continue
                    owned=True;write(claim/'single_validation_owner.json',dict(queue=str(OUT),pid=os.getpid(),gpu=gpu))
                try:job=q.get_nowait()
                except queue.Empty:break
                try:evaluate_job(job,gpu)
                except BaseException:stop.set();raise
                finally:q.task_done()
        finally:
            owner=claim/'single_validation_owner.json'
            if owned and idle(gpu) and owner.exists() and read(owner)['pid']==os.getpid():owner.unlink();claim.rmdir()
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        fs=[pool.submit(worker,g) for g in range(8)]
        while not all(f.done() for f in fs):
            count=sum((dest(j)/'complete.json').exists() for j in jobs)
            write(OUT/'status.json',dict(phase=phase,completed=count,total=len(jobs),utc=time.time()))
            time.sleep(5)
        for f in fs:f.result()
    assert all((dest(j)/'complete.json').exists() for j in jobs)


def choose(p):
    rows=[];selected={}
    for method in METHODS:
        candidates=[]
        for lr in RATES:
            taskrows=[read(OUT/'validation'/method/lr/'single'/task/'scores.json')['rows'][0] for task in p['selection_tasks']]
            candidate=dict(method=method,lr=lr,average_score=sum(x['score'] for x in taskrows)/7,
                average_content_nll=sum(x['content_nll'] for x in taskrows)/7,tasks=taskrows,source=spec(method,lr))
            candidates.append(candidate)
            rows.append(dict(method=method,lr=lr,validation_score=candidate['average_score'],validation_content_nll=candidate['average_content_nll']))
        best=min(candidates,key=lambda c:(-c['average_score'],c['average_content_nll'],float(c['lr'])))
        selected[method]=best;write(OUT/'selection'/f'{method}.json',dict(selected=best,candidates=candidates,criterion=p['criterion']))
    with (OUT/'single_validation_scores.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    return selected


def reuse(job):
    method,lr,task,kind=job['method'],job['lr'],job['task'],job['kind'];k=TASKS.index(task)
    candidates=[]
    prior=read(PIPE/'selection'/f'4b-{method}-independent.json')['selected']
    if lr==prior['lr']:
        candidates.append(ROOT/'runs/trace-single-merge-tables-20261123/4b'/method/f'round{k}'/'scores.json' if kind=='single' else PIPE/'general/4b'/method/'independent/trace_test/scores.json')
    if method=='delta' and lr=='5e-4':
        old=ROOT/'runs/trace-4b-lit-lr5e-4-single-merge-check-20261123'
        candidates.append(old/'single'/f'round{k}'/'scores.json' if kind=='single' else old/'merged/scores.json')
    for path in candidates:
        if path.exists():
            row=next(r for r in read(path)['rows'] if r['task']==task)
            d=dest(job);write(d/'scores.json',dict(rows=[row],average_score=row['score'],average_content_nll=row['content_nll']))
            write(d/'complete.json',dict(job=job,reused_from=str(path),source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()));return


def main():
    OUT.mkdir(exist_ok=True);SCRATCH.mkdir(exist_ok=True)
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'complete.json').exists():return
        write(OUT/'launched.json',dict(pid=os.getpid(),utc=time.time()))
        p=plan()
        order=['5e-4','1e-3','2e-3','2e-4','1e-4','5e-5','3e-5']
        tasks=['C-STANCE','MeetingBank','ScienceQA','Py150','20Minuten','NumGLUE-cm','NumGLUE-ds']
        jobs=[dict(split='validation',method=m,lr=lr,kind='single',task=t) for lr in order for m in METHODS for t in tasks]
        execute(jobs,'single_task_validation');selected=choose(p)
        jobs=[dict(split='test',method=m,lr=selected[m]['lr'],kind=kind,task=t) for m in METHODS for kind in ['single','merged'] for t in TASKS]
        for j in jobs:reuse(j)
        for m in METHODS:
            if any(j['method']==m and j['kind']=='merged' and not (dest(j)/'complete.json').exists() for j in jobs):
                seq=Path(selected[m]['source']['sequence']);model=SCRATCH/f'merged_{m}'
                if model.exists():shutil.rmtree(model)
                write(OUT/'status.json',dict(phase='restore_selected_merge',method=m,lr=selected[m]['lr']))
                run([PY,'-m','scripts.local.trace_pipeline.build_merge',seq,model,1.0,*range(8)],OUT/f'{m}_merge.log',env(),timeout=7200)
                assert read(model/'merge_audit.json')['tensor_sha256']==read(seq/'merge_audit.json')['tensor_sha256']
                write(OUT/f'{m}_merge_verified.json',read(model/'merge_audit.json'))
        execute(jobs,'selected_single_and_merged_test')
        rows=[];summary=[]
        for m in METHODS:
            pair={kind:[read(dest(dict(split='test',method=m,lr=selected[m]['lr'],kind=kind,task=t))/'scores.json')['rows'][0] for t in TASKS] for kind in ['single','merged']}
            for i,t in enumerate(TASKS):rows.append(dict(method=m,lr=selected[m]['lr'],task=t,single=pair['single'][i],merged=pair['merged'][i]))
            summary.append(dict(method=m,lr=selected[m]['lr'],single_validation_score=selected[m]['average_score'],single_test_score=sum(r['score'] for r in pair['single'])/8,merged_test_score=sum(r['score'] for r in pair['merged'])/8))
        write(OUT/'results.json',dict(summary=summary,rows=rows,selection_tasks=p['selection_tasks'],test_tasks=TASKS,criterion=p['criterion']))
        write(OUT/'complete.json',dict(summary=summary,validation_jobs=98,test_jobs=32,utc=time.time()))
        write(OUT/'status.json',dict(phase='completed',utc=time.time()))
        for m in METHODS:
            model=SCRATCH/f'merged_{m}'
            if model.exists():shutil.rmtree(model)


if __name__=='__main__':
    try:main()
    except BaseException:
        write(OUT/'failed.json',dict(traceback=traceback.format_exc()))
        write(OUT/'status.json',dict(phase='failed',utc=time.time()));raise

"""Restore exact historical checkpoints and evaluate only missing TRACE cells."""
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

from scripts.local.trace_pipeline.common import ROOT, PY, SCORE_PY, TASKS, env, idle, read, run, start, stop, write

OUT=ROOT/'runs/trace-8b-full-performance-matrix-20261123'
MODULE='scripts.local.tools.backfill_trace8b_matrix'

def verify_pins():
    for path,digest in read(OUT/'fingerprints.json').items():
        assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==digest,path

def lane(method):
    verify_pins()
    spec=read(OUT/'plan.json')['methods'][method]
    seq=Path(spec['sequence']); data=Path(read(seq/'plan.json')['data'])
    original=read(seq/'eval/scores.json')
    matrix={str(k):dict(original['R'][str(k)]) for k in range(8)}
    dest=OUT/method; dest.mkdir(exist_ok=True)
    scratch=Path('/tmp')/OUT.name/method
    scratch.mkdir(parents=True,exist_ok=True)
    for k in range(7):
        result=dest/'eval'/f'round{k}'; result.mkdir(parents=True,exist_ok=True)
        missing=[t for t in TASKS if t not in matrix[str(k)]]
        assert missing==TASKS[k+1:]
        if not (result/'complete.json').exists():
            verify_pins()
            model=scratch/f'round{k}'
            proof=result/'restore_verified.json'
            if not proof.exists() or not list(model.glob('*.safetensors')):
                if model.exists():shutil.rmtree(model)
                write(dest/'status.json',dict(phase='restoring',round=k,missing_tasks=missing,utc=time.time()))
                source=seq.parent/f'{seq.name}-round{k}'
                run([PY,'-m','scripts.local.trace_pipeline.artifacts','restore',source,model],
                    result/'restore.log',env(),timeout=7200)
                kind='hf_lora' if method=='lora' else 'hf_delta'
                shutil.copy2(source/kind/'verification.json',proof)
            write(dest/'status.json',dict(phase='evaluating',round=k,missing_tasks=missing,utc=time.time()))
            children=[]
            try:
                # Retain the original three-way task assignment and original generator.
                for group,gpu in enumerate(spec['gpus']):
                    tasks=[t for t in TASKS[group::3] if t in missing and not (result/f'{t}.jsonl').exists()]
                    if not tasks:continue
                    e=env(gpu,RAW=1,SEED=42,TEMPERATURE=.1,MAX_NEW_TOKENS=512,MEM_FRACTION=.4,
                          SGLANG_PORT=36000+gpu*100,SGLANG_NCCL_PORT=26000+gpu*100)
                    child=start([PY,spec['generator'],model,result,*[data/t/'test.jsonl' for t in tasks]],
                                result/f'gpu{gpu}.log',e)
                    children.append(child)
                deadline=time.monotonic()+7200
                while any(p.poll() is None for p in children):
                    assert all(p.poll() in [None,0] for p in children),f'Generation failed: {result}'
                    if time.monotonic()>deadline:raise TimeoutError(str(result))
                    time.sleep(5)
                assert all(p.returncode==0 for p in children)
            finally:
                for p in children:
                    if p.poll() is None:stop(p)
            run([SCORE_PY,'-m','scripts.local.trace_pipeline.score',result,data,*missing],result/'score.log')
            scores=read(result/'scores.json')
            assert {r['task'] for r in scores['rows']}==set(missing)
            write(result/'complete.json',dict(round=k,tasks=missing,utc=time.time()))
        for record in read(result/'scores.json')['rows']:
            matrix[str(k)][record['task']]=record['score']
        assert set(matrix[str(k)])==set(TASKS)
        model=scratch/f'round{k}'
        if model.exists():shutil.rmtree(model)
        write(dest/'progress_matrix.json',dict(R=matrix,completed_round=k,utc=time.time()))
    for k in range(8):
        assert len(matrix[str(k)])==8
        for task,value in original['R'][str(k)].items():assert matrix[str(k)][task]==value
    result=copy.deepcopy(original);result['R']=matrix
    result['supplement']=dict(original=str(seq/'eval/scores.json'),new_cells=28,seed=42,
                              old_scores_preserved=True,checkpoint_restore='tensor SHA256 verified')
    write(dest/'matrix.json',result)
    write(dest/'complete.json',dict(new_cells=28,utc=time.time()))
    write(dest/'status.json',dict(phase='completed',utc=time.time()))

def main():
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'complete.json').exists():return
        verify_pins()
        plan=read(OUT/'plan.json')
        gpus=[g for s in plan['methods'].values() for g in s['gpus']]
        claims=ROOT/'runs/toolbench-sweep'
        assert all(idle(g) and not (claims/f'claim{g}').exists() for g in gpus)
        owned=[];children=[]
        try:
            for g in gpus:
                p=claims/f'claim{g}';p.mkdir();owned.append((g,p))
                write(p/'matrix_backfill_owner.json',dict(queue=str(OUT),pid=os.getpid()))
            for method in plan['methods']:
                if (OUT/method/'complete.json').exists():continue
                child=start([PY,'-m',MODULE,method],OUT/f'{method}.log',env())
                children.append((method,child))
            write(OUT/'launched.json',dict(pid=os.getpid(),children={m:p.pid for m,p in children},utc=time.time()))
            while any(p.poll() is None for _,p in children):
                assert all(p.poll() in [None,0] for _,p in children),'Backfill lane failed; inspect logs'
                write(OUT/'status.json',dict(phase='running',workers={m:p.poll() for m,p in children},utc=time.time()))
                time.sleep(5)
            assert all(p.returncode==0 for _,p in children)
            verify_pins()
            run([PY,'-m','scripts.local.tools.export_trace_matrices'],OUT/'export.log',env(),timeout=600)
            write(OUT/'complete.json',dict(new_cells=56,matrices=2,utc=time.time()))
            write(OUT/'status.json',dict(phase='completed',utc=time.time()))
            request=ROOT/'runs/trace-4b-9b-seven-lr-pipeline-20261121/performance_matrix_delivery_request.json'
            d=read(request);d.update(status='exported_ready_for_delivery',
                output=str(ROOT/'runs/trace-selected-performance-matrices-20261123'),
                completed_utc=time.time(),upper_triangle_8b_backfilled=True)
            write(request,d)
        finally:
            for _,p in children:
                if p.poll() is None:stop(p)
            for g,p in owned:
                f=p/'matrix_backfill_owner.json'
                if idle(g) and f.exists() and read(f)['queue']==str(OUT):f.unlink();p.rmdir()

if __name__=='__main__':
    try:
        if len(sys.argv)>1:lane(sys.argv[1])
        else:main()
    except BaseException:
        target=OUT/sys.argv[1] if len(sys.argv)>1 else OUT
        write(target/'failed.json',dict(traceback=traceback.format_exc(),utc=time.time()))
        raise

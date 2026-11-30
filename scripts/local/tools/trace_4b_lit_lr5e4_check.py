"""Matched test evaluation of the existing 4B LiT LR5e-4 independent run."""
import concurrent.futures
import fcntl
import os
from pathlib import Path
import queue
import shutil
import time
import traceback

from scripts.local.trace_pipeline.common import ROOT,PY,SCORE_PY,TASKS,env,idle,read,run,write
from scripts.local.trace_pipeline.worker import evaluate

OUT=ROOT/'runs/trace-4b-lit-lr5e-4-single-merge-check-20261123'
PIPE=ROOT/'runs/trace-4b-9b-seven-lr-pipeline-20261121'
SCRATCH=Path('/tmp')/OUT.name

def export():
    old=[r for r in read(ROOT/'runs/trace-single-merge-tables-20261123/table_data.json') if r['model']=='4b' and r['method']=='delta']
    merged={r['task']:r for r in read(OUT/'merged/scores.json')['rows']}
    result=[]
    for k,t in enumerate(TASKS):
        single=read(OUT/'single'/f'round{k}'/'scores.json')['rows'][0]
        previous=next(r for r in old if r['task']==t)
        assert single['task']==t and single['n']==merged[t]['n']==previous['single']['n']==previous['merged']['n']
        result.append(dict(task=t,lr5e4_single=single,lr5e4_merged=merged[t],lr1e3_single=previous['single'],lr1e3_merged=previous['merged']))
    summary={key:{metric:sum(r[key][metric] for r in result)/8 for metric in ['score','content_nll']} for key in ['lr5e4_single','lr5e4_merged','lr1e3_single','lr1e3_merged']}
    for lr in ['lr5e4','lr1e3']:
        summary[lr+'_change']={metric:summary[lr+'_merged'][metric]-summary[lr+'_single'][metric] for metric in ['score','content_nll']}
    write(OUT/'comparison.json',dict(rows=result,summary=summary))
    lines=['**Qwen3-4B-Base LiT: LR5e-4 vs LR1e-3**','',
           'Official test split; paired task initializations and training order; independent-task sum merge at scale 1. '
           'This is a requested LR diagnostic, not a replacement of the original validation selection.','',
           '| Task | 5e-4 Single-task | 5e-4 Merged | 1e-3 Single-task | 1e-3 Merged |',
           '|---|---:|---:|---:|---:|']
    keys=['lr5e4_single','lr5e4_merged','lr1e3_single','lr1e3_merged']
    for r in result:lines.append('| '+r['task']+' | '+' | '.join(f'{r[k]["score"]:.2f}' for k in keys)+' |')
    for metric,label,digits in [('score','Average ↑',2),('content_nll','Average NLL ↓',3)]:
        vals=[]
        for lr in ['lr5e4','lr1e3']:
            vals.append(f'{summary[lr+"_single"][metric]:.{digits}f}')
            d=summary[lr+'_change'][metric]
            vals.append(f'{summary[lr+"_merged"][metric]:.{digits}f} ({"↑" if d>=0 else "↓"} {abs(d):.{digits}f})')
        lines.append('| **'+label+'** | '+' | '.join(vals)+' |')
    lines+=['','NLL excludes EOS; eight task means are equally weighted; changes use unrounded values.']
    (OUT/'comparison.md').write_text('\n'.join(lines)+'\n')

def main():
    OUT.mkdir(exist_ok=True)
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'complete.json').exists():export();return
        choice=read(PIPE/'candidates/4b/independent/delta/5e-4/complete.json');seq=Path(choice['sequence']);plan=read(seq/'plan.json')
        ref=Path(read(PIPE/'selection/4b-delta-independent.json')['selected']['sequence'])
        checks=[]
        for k in range(8):
            a=read(seq.parent/f'{seq.name}-round{k}'/'independence_audit.json')['ranks']
            b=read(ref.parent/f'{ref.name}-round{k}'/'independence_audit.json')['ranks']
            assert all(x['signature']==y['signature'] and x['task_subseed']==y['task_subseed'] for x,y in zip(a,b,strict=True))
            checks.append(dict(round=k,support_sha256=a[0]['signature']['sha256'],task_seed=a[0]['task_subseed']))
        assert plan['data']==read(ref/'plan.json')['data']
        write(OUT/'plan.json',dict(source=choice,reference_sequence=str(ref),paired_initializations=checks,data=plan['data'],test_tasks=TASKS,train=False,seed=42,merge_scale=1))
        claims=ROOT/'runs/toolbench-sweep';owned=[]
        assert all(idle(g) and not (claims/f'claim{g}').exists() for g in range(8))
        jobs=queue.Queue()
        for k in [4,2,3,7,0,1,5,6]:
            if not (OUT/'single'/f'round{k}'/'complete.json').exists():jobs.put(k)
        def singles(gpu):
            while True:
                try:k=jobs.get_nowait()
                except queue.Empty:return
                dest=OUT/'single'/f'round{k}';dest.mkdir(parents=True,exist_ok=True)
                source=seq.parent/f'{seq.name}-round{k}';model=SCRATCH/f'gpu{gpu}'
                try:
                    if model.exists():shutil.rmtree(model)
                    write(dest/'status.json',dict(phase='restoring',gpu=gpu,utc=time.time()))
                    run([PY,'-m','scripts.local.trace_pipeline.artifacts','restore',source,model],dest/'restore.log',env(),timeout=3600)
                    shutil.copy2(source/'hf_delta/verification.json',dest/'restore_verified.json')
                    write(dest/'status.json',dict(phase='evaluating',gpu=gpu,utc=time.time()))
                    run([PY,'-m','scripts.local.trace_pipeline.evaluate',model,dest,plan['data'],gpu,TASKS[k]],dest/'evaluate.log',env(gpu,TRACE_EVAL_MEMORY_FRACTION='.75'),timeout=7200)
                    run([SCORE_PY,'-m','scripts.local.trace_pipeline.score',dest,plan['data'],TASKS[k]],dest/'score.log',env(),timeout=1800)
                    write(dest/'complete.json',dict(source=str(source),task=TASKS[k],utc=time.time()))
                    write(dest/'status.json',dict(phase='completed',utc=time.time()))
                except BaseException:
                    write(dest/'failed.json',dict(traceback=traceback.format_exc(),utc=time.time()));raise
                finally:
                    if model.exists():shutil.rmtree(model)
                    jobs.task_done()
        def merged():
            if (OUT/'merged/scores.json').exists():return
            model=SCRATCH/'merged_hf'
            if model.exists():shutil.rmtree(model)
            write(OUT/'merged/status.json',dict(phase='restoring',utc=time.time()))
            run([PY,'-m','scripts.local.trace_pipeline.build_merge',seq,model,1.0,*range(8)],OUT/'merged/restore.log',env(),timeout=3600)
            assert read(model/'merge_audit.json')['tensor_sha256']==read(seq/'merge_audit.json')['tensor_sha256']
            shutil.copy2(model/'merge_audit.json',OUT/'merged/restore_verified.json')
            write(OUT/'merged/status.json',dict(phase='evaluating',utc=time.time()))
            # Exactly the original four-way task grouping and generation/NLL evaluator.
            evaluate(model,OUT/'merged',plan['data'],TASKS,[0,1,2,3])
            write(OUT/'merged/complete.json',dict(tasks=8,utc=time.time()))
            write(OUT/'merged/status.json',dict(phase='completed',utc=time.time()))
            shutil.rmtree(model)
        try:
            for gpu in range(8):
                c=claims/f'claim{gpu}';c.mkdir();owned.append((gpu,c))
                write(c/'lr5e4_owner.json',dict(queue=str(OUT),pid=os.getpid()))
            SCRATCH.mkdir(exist_ok=True)
            write(OUT/'launched.json',dict(pid=os.getpid(),utc=time.time()))
            with concurrent.futures.ThreadPoolExecutor(max_workers=5) as pool:
                fs=[pool.submit(merged),*[pool.submit(singles,g) for g in [4,5,6,7]]]
                while not all(f.done() for f in fs):
                    write(OUT/'status.json',dict(phase='running',single_completed=len(list((OUT/'single').glob('round*/complete.json'))),single_total=8,merged_complete=(OUT/'merged/scores.json').exists(),utc=time.time()))
                    time.sleep(5)
                for f in fs:f.result()
            export()
            write(OUT/'complete.json',dict(single_tasks=8,merged_tasks=8,comparison=str(OUT/'comparison.md'),utc=time.time()))
            write(OUT/'status.json',dict(phase='completed',single_completed=8,merged_complete=True,utc=time.time()))
        finally:
            for gpu,c in owned:
                p=c/'lr5e4_owner.json'
                if idle(gpu) and p.exists() and read(p)['pid']==os.getpid():p.unlink();c.rmdir()

if __name__=='__main__':
    try:main()
    except BaseException:
        write(OUT/'failed.json',dict(traceback=traceback.format_exc(),utc=time.time()));raise

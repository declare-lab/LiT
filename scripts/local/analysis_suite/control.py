"""Durable queue: actual preflights, SimpleQA geometry, then TRACE budget experiments."""
import argparse,fcntl,hashlib,json,os,time,traceback,shutil
from pathlib import Path
from scripts.local.trace_pipeline.common import ROOT,PY,read,write,env,idle,start,stop,run,TASKS
from scripts.local.trace_pipeline.worker import evaluate
OUT=ROOT/'runs/simpleqa-full-geometry-and-trace-budgets-20261124'
OWNER='analysis_suite_owner.json'

def claim(gpus):
    acquired=[]
    for g in gpus:
        p=ROOT/f'runs/toolbench-sweep/claim{g}'
        if not idle(g):break
        try:p.mkdir()
        except FileExistsError:break
        write(p/OWNER,dict(queue=str(OUT),pid=os.getpid(),gpu=g));acquired.append(g)
    if len(acquired)==len(gpus):return True
    for g in acquired:
        p=ROOT/f'runs/toolbench-sweep/claim{g}';(p/OWNER).unlink();p.rmdir()
    return False

def release(gpus):
    deadline=time.monotonic()+180
    while not all(idle(g) for g in gpus) and time.monotonic()<deadline:time.sleep(3)
    for g in gpus:
        p=ROOT/f'runs/toolbench-sweep/claim{g}'
        if (p/OWNER).exists() and read(p/OWNER)['pid']==os.getpid() and idle(g):
            (p/OWNER).unlink();p.rmdir()

def acquire(dp):
    options=[list(range(4,8)),list(range(4))] if dp==4 else [list(range(8))]
    while True:
        for gs in options:
            if claim(gs):return gs
        write(OUT/'resource_status.json',dict(phase='waiting_for_gpus',dp=dp,utc=time.time()))
        time.sleep(10)

def execute(spec,smoke=False):
    dest=OUT/('smoke' if smoke else 'training')/spec['name']
    if (dest/'complete.json').exists():return read(dest/'complete.json')
    assert not (dest/'plan.json').exists(),f'Previous unfinished attempt preserved: {dest}'
    gs=acquire(spec['dp']);job=dict(spec,smoke_only=smoke,gpus=gs)
    proof=OUT/'base_cache_verified.json'
    if proof.exists():
        cache=read(proof)
        for f,st in cache['stats'].items():
            actual=Path(f).stat();assert actual.st_size==st['size'] and actual.st_mtime_ns==st['mtime_ns']
        job['loaded_model']=cache['cache']
    if smoke:
        job['steps']=[1,1] if job['kind']=='trace' else [1]
        job['tasks']=job['tasks'][:len(job['steps'])]
        job['points']=[1] if job['kind']=='simpleqa' else []
        if job['kind']=='trace':job['data']=read(OUT/'plan.json')['smoke_trace_data']
    write(dest/'plan.json',job)
    shutil.copy2(ROOT/'scripts/local/analysis_suite/launcher.sh',dest/'launcher.sh')
    lane=15 if len(gs)==8 else (13 if gs[0]==4 else 14)
    folder=dest/'round0'
    e=env(','.join(map(str,gs)),SUITE_JOB=dest,GEOMETRY_OUT=dest,TRACE_EXPECTED_PARAMS=job['trainable_parameters'],SLIME_RESIDENT_DP=job['dp'],SEED=42,DELTA_SEED=42,RAW_SFT=1,DENSITY=job['density'],DELTA_BACKEND=job.get('backend','compact-h2'),LORA_RANK=1,SFT_DATA=os.path.relpath(Path(job['data'])/'round0',ROOT/'data'),RUN_NAME=folder.relative_to(ROOT/'runs'),INIT_DIR=job.get('loaded_model',job['model']),SAVE_HF=folder/'hf',SAVE_ADAPTER_ONLY=int(job['method']!='full'),RECOMPUTE=1,MAX_TOKENS_PER_GPU=12288,MODEL_CFG='qwen3-8B',ROLLOUT_FN='scripts.local.tools.trace_geometry_rollout.generate_rollout')
    p=None
    try:
        p=start(['bash',dest/'launcher.sh',job['method'],128,job['lr'],','.join(map(str,gs)),lane,job['steps'][0]*128],dest/'launcher.log',e)
        write(dest/'process.json',dict(pid=p.pid,gpus=gs))
        last=None;changed=time.monotonic()
        while p.poll() is None:
            progress=read(dest/'progress.json') if (dest/'progress.json').exists() else {}
            if progress!=last:last=progress;changed=time.monotonic()
            assert time.monotonic()-changed<10800,f'No training progress for 3h: {dest}'
            write(OUT/'status.json',dict(phase='smoke_training' if smoke else 'training',job=spec['name'],progress=progress,utc=time.time()))
            gate=dest/'eval_gate.json'
            if gate.exists():
                k=read(gate)['round'];target=dest/'eval'/f'round{k}'
                if not (target/'complete.json').exists():
                    evaluate(dest/f'round{k}/hf',target,job['data'],job['tasks'][:k+1],gs,resident=True,generation_only=True)
                    write(target/'complete.json',dict(tasks=job['tasks'][:k+1]));changed=time.monotonic()
            time.sleep(5)
        assert p.returncode==0 and (dest/'training_complete.json').exists(),f'Trainer failed: {dest}'
        metrics=[]
        for k in range(len(job['tasks'])):
            rr=[json.loads(x) for x in (dest/f'round{k}/metrics.jsonl').read_text().splitlines()]
            train=[r for r in rr if 'train/loss' in r]
            import math
            assert len(train)==job['steps'][k] and all(math.isfinite(r['train/loss']) and r['train/lr-pg_0']==float(job['lr']) for r in train)
            metrics.extend(train)
        result=dict(path=str(dest),smoke_only=smoke,updates=sum(job['steps']),lr=job['lr'])
        if job['kind']=='trace':
            matrix=[{r['task']:r['score'] for r in read(dest/'eval'/f'round{k}'/'scores.json')['rows']} for k in range(len(job['tasks']))]
            n=len(matrix);differences=[matrix[-1][t]-matrix[k][t] for k,t in enumerate(job['tasks'][:-1])]
            result.update(matrix=matrix,OP=sum(matrix[-1].values())/n,BWT=sum(differences)/n,conventional_BWT=sum(differences)/(n-1) if n>1 else None)
        write(dest/'complete.json',result);return result
    except BaseException:
        write(dest/'evaluation_failed.json',dict(traceback=traceback.format_exc()))
        raise
    finally:
        if p is not None and p.poll() is None:stop(p)
        release(gs)

def analysis(smoke=False):
    folder=OUT/('smoke_geometry' if smoke else 'geometry')
    if (folder/'complete.json').exists():return
    e=env(SQA_SUITE_OUT=OUT,SQA_ANALYSIS_SMOKE=int(smoke))
    write(OUT/'status.json',dict(phase='geometry_prepare',smoke_only=smoke))
    run([PY,'-m','scripts.local.analysis_suite.geometry','prepare'],folder/'prepare.log',e,timeout=21600)
    gs=acquire(4 if smoke else 8);children=[]
    try:
        run([PY,'-m','scripts.local.analysis_suite.geometry','smoke'],folder/'smoke.log',dict(e,CUDA_VISIBLE_DEVICES=str(gs[0])),timeout=7200)
        if not smoke:
            children=[start([PY,'-m','scripts.local.analysis_suite.geometry','worker'],folder/f'worker{g}.log',dict(e,CUDA_VISIBLE_DEVICES=str(g))) for g in gs[:6]]
            children.append(start([PY,'-m','scripts.local.analysis_suite.geometry','spectra'],folder/'spectra.log',dict(e,CUDA_VISIBLE_DEVICES=str(gs[6]))))
            children.append(start([PY,'-m','scripts.local.analysis_suite.geometry','directions'],folder/'directions.log',e))
            while any(p.poll() is None for p in children):
                assert all(p.poll() in [None,0] for p in children),'Geometry worker failed'
                write(OUT/'status.json',dict(phase='geometry_analysis',completed_jobs=len(list((folder/'results').glob('*.json'))),utc=time.time()));time.sleep(15)
            run([PY,'-m','scripts.local.analysis_suite.geometry','report'],folder/'report.log',e)
        else:write(folder/'complete.json',dict(smoke_only=True,actual_perturbations_verified=True))
    finally:
        for p in children:
            if p.poll() is None:stop(p)
        release(gs)

def main(mode, wait=False):
    with (OUT/'queue.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        write(OUT/'queue_process.json',dict(pid=os.getpid(),mode=mode))
        plan=read(OUT/'plan.json')
        try:
            if mode!='budgets-direct':
                for job in plan['simpleqa']:execute(job,True)
                if mode=='training-smokes':
                    write(OUT/'training_smokes_complete.json',dict(complete=True));return
                analysis(True)
                for job in plan['simpleqa']:execute(job)
                analysis(False)
                write(OUT/'simpleqa_complete.json',dict(geometry=str(OUT/'geometry')))
            from scripts.local.analysis_suite.budget_report import main as budget_report
            errors=[]
            for job in plan['trace_budgets']:
                try:
                    if mode!='budgets-direct':execute(job,True)
                    execute(job)
                except Exception:
                    errors.append(dict(job=job['name'],traceback=traceback.format_exc()));write(OUT/'budget_failures.json',errors)
                budget_report()
            write(OUT/'status.json',dict(phase='completed' if not errors else 'completed_with_failures',failures=errors))
            if not errors:write(OUT/'complete.json',dict(complete=True))
        except BaseException:
            write(OUT/'failed.json',dict(traceback=traceback.format_exc()));write(OUT/'status.json',dict(phase='failed'));raise
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--mode',choices=['all','training-smokes','budgets-direct'],default='all');p.add_argument('--wait',action='store_true');a=p.parse_args();main(a.mode,a.wait)

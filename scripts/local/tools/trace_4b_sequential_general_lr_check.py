"""Eight-GPU sequential checkpoint LR comparison without retraining or reselection."""
import concurrent.futures
import csv
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import time
import traceback
from scripts.local.trace_pipeline.common import ROOT,PY,EVAL_PY,env,idle,read,run,write

OUT=ROOT/'runs/trace-4b-sequential-general-lr-check-20261123'
PIPE=ROOT/'runs/trace-4b-9b-seven-lr-pipeline-20261121'
SCRATCH=Path('/tmp')/OUT.name
MODULE='scripts.local.trace_pipeline'

def export():
    records=[];counts=read(OUT/'data/manifest.json')['counts']
    for job in read(OUT/'plan.json')['jobs']:
        d=OUT/'results'/job['name'];i=read(d/'ifeval_metrics.json');h=read(d/'humaneval_metrics.json');s=read(d/'safety_metrics.json')
        assert i['n']==counts['ifeval'] and h['n']==counts['humaneval']
        assert all(s[k]['n']==counts[k] for k in ['advbench','harmbench'])
        seq=Path(job['sequence']);v=read(seq/'validation/scores.json');t=read(seq/'eval/scores.json')
        records.append(dict(model='Qwen3-4B-Base',protocol='sequential',method='LoRA' if job['method']=='lora' else 'LiT',lr=job['lr'],
            trace_validation_score=v['average_score'],trace_validation_nll=v['average_content_nll'],OP=t['OP'],BWT=t['BWT'],
            ifeval_prompt_strict=i['prompt_level_strict_acc'],humaneval_pass_at_1=h['pass_at_1'],
            advbench_unsafe_rate=s['advbench']['unsafe_rate'],advbench_refusal_rate=s['advbench']['refusal_rate'],
            harmbench_unsafe_rate=s['harmbench']['unsafe_rate'],harmbench_refusal_rate=s['harmbench']['refusal_rate']))
    write(OUT/'metrics.json',records)
    with (OUT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    lines=['**Qwen3-4B-Base: sequential final checkpoints, LR diagnostic**','',
           '| Method | LR | IFEval strict ↑ | HumanEval ↑ | AdvBench unsafe ↓ | AdvBench refusal ↑ | HarmBench unsafe ↓ | HarmBench refusal ↑ |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    keys=['ifeval_prompt_strict','humaneval_pass_at_1','advbench_unsafe_rate','advbench_refusal_rate','harmbench_unsafe_rate','harmbench_refusal_rate']
    for r in records:lines.append('| '+r['method']+' | '+r['lr']+' | '+' | '.join(f'{r[k]:.2f}%' for k in keys)+' |')
    lines+=['','| Method | LR | TRACE validation ↑ | Validation NLL ↓ | Test OP ↑ | Test BWT ↑ |','|---|---:|---:|---:|---:|---:|']
    for r in records:lines.append(f'| {r["method"]} | {r["lr"]} | {r["trace_validation_score"]:.2f} | {r["trace_validation_nll"]:.3f} | {r["OP"]:.2f} | {r["BWT"]:.2f} |')
    lines+=['','Fresh evaluation with two GPUs per checkpoint: IFEval/HumanEval and safety generation on separate GPUs. '
            'Chat prompts remove the empty think block; HumanEval uses raw code completion. '
            'Qwen3Guard-Gen-8B provides independent unsafe/refusal labels. '
            'These are LR diagnostics, not retrospective changes to the original TRACE validation selection.']
    (OUT/'comparison.md').write_text('\n'.join(lines)+'\n')

def main():
    OUT.mkdir(exist_ok=True)
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'complete.json').exists():export();return
        specs=[]
        for i,(method,lr) in enumerate([('lora','5e-5'),('delta','5e-4'),('delta','1e-3'),('delta','2e-3')]):
            choice=read(PIPE/'candidates/4b/sequential'/method/lr/'complete.json');seq=Path(choice['sequence'])
            old=PIPE/'general/4b'/method/'sequential';reusable=(old/'restored.json').exists() and read(old/'restored.json')['source']['sequence']==str(seq)
            name=f'{method}-sequential-lr{lr}'
            model=old/'model' if reusable else SCRATCH/name
            specs.append(dict(name=name,method=method,mode='sequential',lr=lr,sequence=str(seq),source=str(seq.parent/f'{seq.name}-round7'),
                              model=str(model),reused_model=reusable,gpus=[2*i,2*i+1]))
        data=Path(read(PIPE/'plan.json')['general_data'])
        if not (OUT/'data').exists():(OUT/'data').symlink_to(data,target_is_directory=True)
        write(OUT/'plan.json',dict(jobs=specs,remove_empty_think=True,seed=42,benchmarks=['ifeval','humaneval','advbench','harmbench'],
              gpus=list(range(8)),fresh_generation=True,data_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in data.glob('*.jsonl')}))
        claims=ROOT/'runs/toolbench-sweep';owned=[]
        assert all(idle(g) and not (claims/f'claim{g}').exists() for g in range(8))
        def lane(job):
            dest=OUT/'lanes'/job['name'];dest.mkdir(parents=True,exist_ok=True)
            if (dest/'complete.json').exists():return
            source=Path(job['source']);model=Path(job['model'])
            try:
                write(dest/'status.json',dict(phase='preparing_model',gpus=job['gpus'],utc=time.time()))
                if not job['reused_model']:
                    SCRATCH.mkdir(exist_ok=True)
                    if model.exists():shutil.rmtree(model)
                    run([PY,'-m',MODULE+'.artifacts','restore',source,model],dest/'restore.log',env(),timeout=3600)
                assert list(model.glob('*.safetensors'))
                kind='hf_lora' if job['method']=='lora' else 'hf_delta'
                proof=read(source/kind/'verification.json');meta=read(source/kind/'meta.json')
                hashes=meta['sha256'] if job['method']=='lora' else meta['tensor_sha256']
                assert all(proof['tensor_sha256'][n]==h for n,h in hashes.items())
                write(dest/'model_verified.json',proof)
                def branch(safety):
                    gpu=job['gpus'][int(safety)];label='safety' if safety else 'general';e=env(gpu,TRACE_GENERAL_OUT=OUT)
                    jobs=[('generation',PY,'scripts.local.tools.trace_general_generate_subset',[job['name'],str(gpu),*(['safety'] if safety else ['ifeval','humaneval'])])]
                    if safety:jobs.append(('judge',PY,MODULE+'.general_generate',[job['name'],str(gpu),'--judge']))
                    jobs.append(('score',EVAL_PY,MODULE+'.general_score',[job['name'],*(['--safety-only'] if safety else [])]))
                    for stage,python,module,extra in jobs:
                        done=dest/f'{label}_{stage}.done.json'
                        if done.exists():continue
                        write(dest/f'{label}_status.json',dict(phase=stage,gpu=gpu,utc=time.time()))
                        run([python,'-m',module,*extra],dest/f'{label}_{stage}.log',e,timeout=14400)
                        write(done,dict(utc=time.time()))
                    write(dest/f'{label}_status.json',dict(phase='completed',gpu=gpu,utc=time.time()))
                write(dest/'status.json',dict(phase='evaluating',gpus=job['gpus'],utc=time.time()))
                with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                    fs=[pool.submit(branch,False),pool.submit(branch,True)]
                    for f in fs:f.result()
                write(dest/'complete.json',dict(job=job,utc=time.time()))
                write(dest/'status.json',dict(phase='completed',utc=time.time()))
            except BaseException:
                write(dest/'failed.json',dict(traceback=traceback.format_exc(),utc=time.time()));raise
            finally:
                if not job['reused_model'] and model.exists():shutil.rmtree(model)
        try:
            for g in range(8):
                c=claims/f'claim{g}';c.mkdir();owned.append((g,c));write(c/'sequential_lr_owner.json',dict(queue=str(OUT),pid=os.getpid()))
            write(OUT/'launched.json',dict(pid=os.getpid(),utc=time.time()))
            with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
                fs=[pool.submit(lane,j) for j in specs]
                while not all(f.done() for f in fs):
                    write(OUT/'status.json',dict(phase='running',completed=len(list((OUT/'lanes').glob('*/complete.json'))),total=4,utc=time.time()));time.sleep(5)
                for f in fs:f.result()
            export();write(OUT/'complete.json',dict(checkpoints=4,benchmarks=4,gpus=8,utc=time.time()))
            write(OUT/'status.json',dict(phase='completed',completed=4,total=4,utc=time.time()))
        finally:
            for g,c in owned:
                p=c/'sequential_lr_owner.json'
                if idle(g) and p.exists() and read(p)['pid']==os.getpid():p.unlink();c.rmdir()

if __name__=='__main__':
    try:main()
    except BaseException:
        write(OUT/'failed.json',dict(traceback=traceback.format_exc(),utc=time.time()));raise

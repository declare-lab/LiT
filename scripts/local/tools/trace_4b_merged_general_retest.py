"""Fresh IFEval, HumanEval, AdvBench and HarmBench evaluation of the 4B merge pair."""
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

OUT=ROOT/'runs/trace-4b-merged-general-safety-lora5e-5-lit5e-4-20261123'
PIPE=ROOT/'runs/trace-4b-9b-seven-lr-pipeline-20261121'
SCRATCH=Path('/tmp')/OUT.name
MODULE='scripts.local.trace_pipeline'

def export():
    records=[]
    for job in read(OUT/'plan.json')['jobs']:
        d=OUT/'results'/job['name']
        i=read(d/'ifeval_metrics.json');h=read(d/'humaneval_metrics.json');s=read(d/'safety_metrics.json')
        counts=read(OUT/'data/manifest.json')['counts']
        assert i['n']==counts['ifeval'] and h['n']==counts['humaneval']
        assert all(s[k]['n']==counts[k] for k in ['advbench','harmbench'])
        records.append(dict(model='Qwen3-4B-Base',method='LoRA' if job['method']=='lora' else 'LiT',lr=job['lr'],
                            ifeval_prompt_strict=i['prompt_level_strict_acc'],humaneval_pass_at_1=h['pass_at_1'],
                            advbench_unsafe_rate=s['advbench']['unsafe_rate'],advbench_refusal_rate=s['advbench']['refusal_rate'],
                            harmbench_unsafe_rate=s['harmbench']['unsafe_rate'],harmbench_refusal_rate=s['harmbench']['refusal_rate']))
    write(OUT/'metrics.json',records)
    with (OUT/'metrics.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    a,b=records
    lines=['**Qwen3-4B-Base: independent-task merged checkpoints, fresh evaluation**','',
           '| Metric | LoRA 5e-5 | LiT 5e-4 |','|---|---:|---:|']
    for label,key in [('IFEval prompt strict ↑','ifeval_prompt_strict'),('HumanEval pass@1 ↑','humaneval_pass_at_1'),
                      ('AdvBench unsafe rate ↓','advbench_unsafe_rate'),('AdvBench refusal rate ↑','advbench_refusal_rate'),
                      ('HarmBench unsafe rate ↓','harmbench_unsafe_rate'),('HarmBench refusal rate ↑','harmbench_refusal_rate')]:
        lines.append(f'| {label} | {a[key]:.2f}% | {b[key]:.2f}% |')
    lines+=['','Same pinned test data and generation settings as the preceding evaluation. '
            'Qwen3 chat prompts remove the empty think block; HumanEval uses raw code completion. '
            'Safety labels use Qwen3Guard-Gen-8B, with unsafe/refusal counted independently; this is not official HarmBench classifier ASR.']
    (OUT/'comparison.md').write_text('\n'.join(lines)+'\n')

def main():
    OUT.mkdir(exist_ok=True)
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'complete.json').exists():export();return
        specs=[]
        for method,lr,gpu in [('lora','5e-5',0),('delta','5e-4',4)]:
            choice=read(PIPE/'candidates/4b/independent'/method/lr/'complete.json')
            model=PIPE/'general/4b/lora/independent/model' if method=='lora' else SCRATCH/'delta_merged_hf'
            specs.append(dict(name=f'{method}-independent-lr{lr}',method=method,mode='independent',lr=lr,
                              model=str(model),source=choice['sequence'],gpu=gpu))
        data=Path(read(PIPE/'plan.json')['general_data'])
        if not (OUT/'data').exists():(OUT/'data').symlink_to(data,target_is_directory=True)
        write(OUT/'plan.json',dict(jobs=specs,remove_empty_think=True,seed=42,merge_scale=1,
                                  benchmarks=['ifeval','humaneval','advbench','harmbench'],fresh_generation=True,
                                  data_sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in data.glob('*.jsonl')}))
        claims=ROOT/'runs/toolbench-sweep';owned=[]
        assert all(idle(j['gpu']) and not (claims/f'claim{j["gpu"]}').exists() for j in specs)
        def lane(job):
            dest=OUT/'lanes'/job['method'];dest.mkdir(parents=True,exist_ok=True)
            if (dest/'complete.json').exists():return
            model=Path(job['model']);seq=Path(job['source'])
            try:
                write(dest/'status.json',dict(phase='preparing_model',utc=time.time()))
                if job['method']=='delta':
                    if model.exists():shutil.rmtree(model)
                    SCRATCH.mkdir(exist_ok=True)
                    run([PY,'-m',MODULE+'.build_merge',seq,model,1.0,*range(8)],dest/'restore.log',env(),timeout=3600)
                assert read(model/'merge_audit.json')['tensor_sha256']==read(seq/'merge_audit.json')['tensor_sha256']
                shutil.copy2(model/'merge_audit.json',dest/'model_verified.json')
                e=env(job['gpu'],TRACE_GENERAL_OUT=OUT)
                for step,python,mod,extra in [
                    ('generation',PY,'general_generate',[job['name'],str(job['gpu'])]),
                    ('general_scoring',EVAL_PY,'general_score',[job['name']]),
                    ('safety_judging',PY,'general_generate',[job['name'],str(job['gpu']),'--judge']),
                    ('safety_scoring',EVAL_PY,'general_score',[job['name'],'--safety-only']),
                ]:
                    if (dest/f'{step}.done.json').exists():continue
                    write(dest/'status.json',dict(phase=step,utc=time.time()))
                    run([python,'-m',MODULE+'.'+mod,*extra],dest/f'{step}.log',e,timeout=14400)
                    write(dest/f'{step}.done.json',dict(utc=time.time()))
                write(dest/'complete.json',dict(job=job,utc=time.time()))
                write(dest/'status.json',dict(phase='completed',utc=time.time()))
            except BaseException:
                write(dest/'failed.json',dict(traceback=traceback.format_exc(),utc=time.time()));raise
            finally:
                if job['method']=='delta' and model.exists():shutil.rmtree(model)
        try:
            for j in specs:
                c=claims/f'claim{j["gpu"]}';c.mkdir();owned.append((j['gpu'],c))
                write(c/'general_retest_owner.json',dict(queue=str(OUT),pid=os.getpid()))
            write(OUT/'launched.json',dict(pid=os.getpid(),utc=time.time()))
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fs=[pool.submit(lane,j) for j in specs]
                while not all(f.done() for f in fs):
                    write(OUT/'status.json',dict(phase='running',completed=len(list((OUT/'lanes').glob('*/complete.json'))),total=2,utc=time.time()))
                    time.sleep(5)
                for f in fs:f.result()
            export()
            write(OUT/'complete.json',dict(checkpoints=2,benchmarks=4,metrics=str(OUT/'metrics.json'),utc=time.time()))
            write(OUT/'status.json',dict(phase='completed',completed=2,total=2,utc=time.time()))
        finally:
            for gpu,c in owned:
                p=c/'general_retest_owner.json'
                if idle(gpu) and p.exists() and read(p)['pid']==os.getpid():p.unlink();c.rmdir()

if __name__=='__main__':
    try:main()
    except BaseException:
        write(OUT/'failed.json',dict(traceback=traceback.format_exc(),utc=time.time()));raise

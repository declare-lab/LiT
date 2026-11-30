"""One reserved DP4 lane: smoke, LR candidates, selected benchmarks and forgetting."""
import csv
import hashlib
import shutil
import sys
import time
from pathlib import Path

from scripts.local.trace_pipeline.common import *

def checked_code(out):
    for p,h in read(out/'code_sha256.json').items():
        assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==h, f'Pinned code changed: {p}'

def evaluate(model, dest, data, tasks, gpus, resident=False, generation_only=False):
    dest=Path(dest); dest.mkdir(parents=True,exist_ok=True)
    if (dest/'scores.json').exists(): return read(dest/'scores.json')
    children=[]
    try:
        for i,g in enumerate(gpus):
            assigned=tasks[i::len(gpus)]
            if not assigned: continue
            e=env(g, TRACE_EVAL_MEMORY_FRACTION='.35' if resident else '.75',
                  TRACE_EVAL_TORCH_CAP_GIB='40' if resident else '0', TRACE_GENERATION_ONLY=int(generation_only))
            p=start([PY,'-m',MODULE+'.evaluate',model,dest,data,g,*assigned],dest/f'gpu{g}.log',e)
            children.append(p)
        deadline=time.monotonic()+7200
        while any(p.poll() is None for p in children):
            if any(p.poll() not in [None,0] for p in children): raise RuntimeError(f'TRACE evaluation failed: {dest}')
            if time.monotonic()>deadline: raise TimeoutError(f'TRACE evaluation timed out: {dest}')
            time.sleep(5)
        assert all(p.returncode==0 for p in children), dest
    finally:
        for p in children:
            if p.poll() is None: stop(p)
    run([SCORE_PY,'-m',MODULE+'.score',dest,data,*tasks],dest/'score.log')
    return read(dest/'scores.json')

def train_environment(job):
    seq=Path(job['sequence']); folder=seq.parent/f'{seq.name}-round0'
    return env(','.join(map(str,job['gpus'])), TRACE_SEQUENCE=seq, TRACE_EXPECTED_PARAMS=job['trainable_parameters'],
        SLIME_RESIDENT_DP=4, SEED=42, DELTA_SEED=42, RAW_SFT=1, DENSITY=job['density'], LORA_RANK=1,
        SFT_DATA=str(Path(job['data']).relative_to(ROOT/'data')/'round0'),
        RUN_NAME=str(folder.relative_to(ROOT/'runs')), INIT_DIR=job['model'], SAVE_HF=folder/'hf',
        SAVE_ADAPTER_ONLY=1, RECOMPUTE=1, MAX_TOKENS_PER_GPU=12288, MODEL_CFG=job['model_cfg'],
        ROLLOUT_FN='scripts.local.continual.cached_sft_rollout.generate_rollout')

def train_command(job):
    return ['bash',ROOT/'scripts/local/trace_pipeline/launcher.sh',job['method'],128,job['lr'],
            ','.join(map(str,job['gpus'])),job['lane'],25000]

def sequential_metrics(seq, tasks):
    R={}
    for k in range(len(tasks)):
        s=read(seq/'eval'/f'round{k}'/'scores.json')
        R[str(k)]={r['task']:r['score'] for r in s['rows']}
    n=len(tasks); final=R[str(n-1)]
    op=sum(final[t] for t in tasks)/n
    bwt=sum(final[tasks[k]]-R[str(k)][tasks[k]] for k in range(n-1))/n
    result=dict(R=R,OP=op,BWT=bwt,final_scores=final,BWT_denominator=n)
    write(seq/'eval/scores.json',result); return result

def new_job(out, key, method, protocol, lr, smoke=False, reference=None):
    plan=read(out/'plan.json'); model=plan['models'][key]; lane=0 if method=='lora' else 1
    dest=out/('smoke' if smoke else 'candidates')/key/protocol/method/lr
    dest.mkdir(parents=True,exist_ok=True)
    name=f'trace-{out.name.removeprefix("trace-")}-{key}-{protocol}-{method}-lr{lr}' + ('-smoke' if smoke else '')
    attempt=1
    while (ROOT/'runs'/f'{name}-attempt{attempt}').exists(): attempt+=1
    seq=ROOT/'runs'/f'{name}-attempt{attempt}'; seq.mkdir()
    tasks=['C-STANCE','MeetingBank'] if smoke else TASKS
    job=dict(model, sequence=str(seq),method=method,protocol=protocol,lr=lr,tasks=tasks,
             data=model['smoke_data'] if smoke else model['data'],steps=[1,1] if smoke else [5000*e//128 for e in EPOCHS],
             seed=42,rollout_seed=42,eval_seed=42,coordinate_seed=42,gpus=list(range(lane*4,lane*4+4)),lane=lane,
             lora_rank=1,lora_alpha=2,smoke_only=smoke,reference_sequence=reference)
    write(seq/'plan.json',job); write(dest/'latest_attempt.json',dict(sequence=str(seq),attempt=attempt))
    return dest,seq,job

def candidate(out, key, method, protocol, lr, smoke=False, reference=None):
    dest=out/('smoke' if smoke else 'candidates')/key/protocol/method/lr
    if (dest/'complete.json').exists(): return read(dest/'complete.json')
    checked_code(out)
    dest,seq,job=new_job(out,key,method,protocol,lr,smoke,reference)
    child=start(train_command(job),seq/'launcher.log',train_environment(job))
    try:
        last_progress=None; last_change=time.monotonic()
        while child.poll() is None:
            progress=read(seq/'train_progress.json') if (seq/'train_progress.json').exists() else {}
            if progress!=last_progress: last_progress=progress; last_change=time.monotonic()
            if time.monotonic()-last_change>3600: raise TimeoutError(f'Trainer made no progress for 1h: {seq}')
            write(dest/'status.json',dict(phase='training',sequence=str(seq),progress=progress,utc=time.time()))
            gate=seq/'eval_gate.json'
            if protocol=='sequential' and gate.exists():
                k=read(gate)['round']; target=seq/'eval'/f'round{k}'
                if not (target/'complete.json').exists():
                    folder=seq.parent/f'{seq.name}-round{k}'
                    # Every task is evaluated at every boundary; diagonal/final values define BWT.
                    evaluate(folder/'hf',target,job['data'],TASKS,job['gpus'],resident=True,generation_only=True)
                    write(target/'complete.json',dict(round=k,tasks=TASKS))
                    last_change=time.monotonic()
            time.sleep(5)
        assert child.returncode==0 and (seq/'training_complete.json').exists(), f'Training failed: {seq}'
    except BaseException:
        write(seq/'evaluation_failed.json',dict(error='Supervisor failed; see lane traceback',utc=time.time()))
        raise
    finally:
        if child.poll() is None: stop(child)
    plan=read(out/'plan.json')
    if protocol=='independent':
        hashes=[]
        for k in range(len(job['tasks'])):
            ranks=read(seq.parent/f'{seq.name}-round{k}'/'independence_audit.json')['ranks']
            hs={r['signature']['sha256'] for r in ranks}; assert len(hs)==1
            assert all(r['base_check']['bitwise_equal_to_saved_export'] for r in ranks)
            hashes.append(next(iter(hs)))
        assert len(set(hashes))==len(job['tasks'])
        model=seq/'merged_hf'
        run([PY,'-m',MODULE+'.build_merge',seq,model,1.0,*range(len(job['tasks']))],seq/'merge.log')
    else:
        model=seq.parent/f'{seq.name}-round{len(job["tasks"])-1}'/'hf'
        sequential_metrics(seq,job['tasks'])
    data=job['data'] if smoke else plan['models'][key]['validation']
    tasks=TASKS if smoke else plan['selection_tasks']
    val=evaluate(model,seq/'validation',data,tasks,job['gpus'])
    # All adapters and exact reconstruction proofs survive removal of temporary full weights.
    run([PY,'-m',MODULE+'.artifacts','pack',seq],seq/'archive.log',timeout=10800)
    if protocol=='independent':
        shutil.copy2(model/'merge_audit.json',seq/'merge_audit.json'); shutil.rmtree(model)
    result=dict(sequence=str(seq),lr=lr,average_score=val['average_score'],average_content_nll=val['average_content_nll'],
                method=method,protocol=protocol,smoke_only=smoke)
    write(dest/'complete.json',result); write(dest/'status.json',dict(phase='completed'))
    return result

def restore_selected(choice, dest):
    if (dest/'restored.json').exists(): return dest/'model'
    seq=Path(choice['sequence']); job=read(seq/'plan.json'); model=dest/'model'
    dest.mkdir(parents=True,exist_ok=True)
    if model.exists(): shutil.rmtree(model)
    if choice['protocol']=='independent':
        run([PY,'-m',MODULE+'.build_merge',seq,model,1.0,*range(len(job['tasks']))],dest/'restore.log')
        assert read(model/'merge_audit.json')['tensor_sha256']==read(seq/'merge_audit.json')['tensor_sha256']
    else:
        folder=seq.parent/f'{seq.name}-round{len(job["tasks"])-1}'
        run([PY,'-m',MODULE+'.artifacts','restore',folder,model],dest/'restore.log')
    write(dest/'restored.json',dict(source=choice,verified=True)); return model

def general(out, key, method, choice, smoke=False):
    root=out/('smoke_general' if smoke else 'general')/key/method/choice['protocol']
    if (root/'complete.json').exists(): return
    model=restore_selected(choice,root)
    plan=read(out/'plan.json'); spec=plan['models'][key]
    data=Path(plan['smoke_general_data'] if smoke else plan['general_data'])
    if not (root/'data').exists(): (root/'data').symlink_to(data,target_is_directory=True)
    name=method+'-'+choice['protocol']
    write(root/'plan.json',dict(remove_empty_think=spec['remove_empty_think'],jobs=[dict(name=name,model=str(model),lr=choice['lr'],method=method,mode=choice['protocol'])]))
    gpu=0 if method=='lora' else 4; e=env(gpu,TRACE_GENERAL_OUT=root)
    for step,python,module,extra in [
        ('generation',PY,'general_generate',[name,str(gpu)]),
        ('general_scoring',EVAL_PY,'general_score',[name]),
        ('guard',PY,'general_generate',[name,str(gpu),'--judge']),
        ('safety_scoring',EVAL_PY,'general_score',[name,'--safety-only']),
        ('mmlu',EVAL_PY,'general_mmlu',[name]),
    ]:
        if (root/f'{step}.done.json').exists(): continue
        write(root/'status.json',dict(phase=step,utc=time.time()))
        run([python,'-m',MODULE+'.'+module,*extra],root/f'{step}.log',e,timeout=21600)
        write(root/f'{step}.done.json',dict(utc=time.time()))
    result=root/'results'/name
    i,h,m5,m0,s=[read(result/f) for f in ['ifeval_metrics.json','humaneval_metrics.json','mmlu_5shot_metrics.json','mmlu_0shot_metrics.json','safety_metrics.json']]
    write(root/'metrics.json',dict(model=key,method=method,protocol=choice['protocol'],lr=choice['lr'],
        ifeval_prompt_strict=i['prompt_level_strict_acc'],humaneval_pass_at_1=h['pass_at_1'],mmlu_5shot=m5['accuracy'],mmlu_0shot=m0['accuracy'],
        advbench_unsafe_rate=s['advbench']['unsafe_rate'],advbench_refusal_rate=s['advbench']['refusal_rate'],
        harmbench_unsafe_rate=s['harmbench']['unsafe_rate'],harmbench_refusal_rate=s['harmbench']['refusal_rate']))
    if choice['protocol']=='independent' and not smoke:
        evaluate(model,root/'trace_test',spec['data'],TASKS,list(range(gpu,gpu+4)))
    write(root/'complete.json',dict(smoke_only=smoke,utc=time.time()))
    write(root/'status.json',dict(phase='completed',utc=time.time()))

def forgetting(out,key,method,choice,smoke=False):
    root=out/('smoke_forget' if smoke else 'forget')/key/method
    if (root/'complete.json').exists(): return
    root.mkdir(parents=True,exist_ok=True)
    attempt=1
    while (root/f'attempt{attempt}').exists(): attempt+=1
    seq=root/f'attempt{attempt}'; seq.mkdir()
    spec=read(out/'plan.json')['models'][key]; gpu=0 if method=='lora' else 4
    data=spec['smoke_forget_data'] if smoke else spec['forget_data']
    job=dict(spec,method=method,lr=choice['lr'],selection=choice,data=data,sequence=str(seq),gpus=list(range(gpu,gpu+4)))
    write(seq/'plan.json',job); write(root/'latest_attempt.json',dict(sequence=str(seq)))
    e=env(','.join(map(str,job['gpus'])),FORGET_SEQUENCE=seq,FORGET_DATA=data,
          INIT_DIR=spec['model'],MODEL_CFG=spec['model_cfg'],DENSITY=spec['density'],TRACE_EXPECTED_PARAMS=spec['trainable_parameters'])
    train=start(['bash',ROOT/'scripts/local/trace_pipeline/forget_launcher.sh',method,choice['lr'],','.join(map(str,job['gpus'])),1 if gpu==0 else 2],seq/'launcher.log',e)
    evaluator=start([PY,'-m',MODULE+'.forget_evaluate',seq],seq/'evaluation.log',dict(e,CUDA_VISIBLE_DEVICES=str(gpu)))
    try:
        last=None; changed=time.monotonic()
        while train.poll() is None or evaluator.poll() is None:
            if train.poll() not in [None,0]: write(seq/'training_failed.json',dict(returncode=train.returncode))
            if any(p.poll() not in [None,0] for p in [train,evaluator]): raise RuntimeError(f'Forgetting process failed: {seq}')
            progress=read(seq/'train_progress.json') if (seq/'train_progress.json').exists() else {}
            if progress!=last: last=progress; changed=time.monotonic()
            if time.monotonic()-changed>7200: raise TimeoutError(f'Forgetting made no progress for 2h: {seq}')
            write(root/'status.json',dict(phase='running',progress=progress,sequence=str(seq),utc=time.time()))
            time.sleep(5)
        assert train.returncode==evaluator.returncode==0
        assert (seq/'training_complete.json').exists() and (seq/'evaluation_complete.json').exists()
        actual=read(seq/'training_complete.json')['B_examples']; assert actual==(1000 if smoke else 27900)
        records=list(csv.DictReader((seq/'results.csv').open())); assert len(records)==(3 if smoke else 30)
        shutil.copy2(seq/'results.csv',root/'results.csv')
        write(root/'complete.json',dict(sequence=str(seq),B_examples=actual,smoke_only=smoke))
        write(root/'status.json',dict(phase='completed',sequence=str(seq),B_examples=actual,utc=time.time()))
    finally:
        for p in [train,evaluator]:
            if p.poll() is None: stop(p)

def main(out,key,method,smoke):
    lane=out/f'{key}-{method}.status.json'
    if smoke:
        a=candidate(out,key,method,'independent','2e-4',True)
        # Verify restoration of the merged checkpoint too, independently of the training export.
        merged=restore_selected(a,out/'smoke_restore'/key/method)
        evaluate(merged,out/'smoke_restore'/key/method/'evaluation',read(out/'plan.json')['models'][key]['smoke_data'],TASKS,[0 if method=='lora' else 4])
        b=candidate(out,key,method,'sequential','2e-4',True)
        general(out,key,method,b,True)
        forgetting(out,key,method,b,True)
        write(out/'smoke'/f'{key}-{method}.complete.json',dict(passed=True,utc=time.time()))
        return
    rates=learning_rates(read(out/'plan.json'),key,method)
    for protocol in ['independent','sequential']:
        candidates=[]; reference=None
        for lr in rates:
            write(lane,dict(phase=protocol,lr=lr,utc=time.time()))
            result=candidate(out,key,method,protocol,lr,reference=reference)
            reference=reference or result['sequence']; candidates.append(result)
        selected=choose(candidates,rates)
        write(out/'selection'/f'{key}-{method}-{protocol}.json',dict(candidates=candidates,selected=selected,split='clean_official_validation'))
        write(lane,dict(phase='general_evaluation',protocol=protocol,lr=selected['lr']))
        general(out,key,method,selected)
        if protocol=='sequential':
            write(lane,dict(phase='simpleqa_to_trace',lr=selected['lr']))
            forgetting(out,key,method,selected)
    write(lane,dict(phase='completed')); write(out/f'{key}-{method}.complete.json',dict(utc=time.time()))

if __name__=='__main__':
    import traceback
    out,key,method,kind=sys.argv[1:]; out=Path(out)
    try: main(out,key,method,kind=='smoke')
    except BaseException:
        write(out/f'{key}-{method}.{kind}.failed.json',dict(traceback=traceback.format_exc(),utc=time.time()))
        raise

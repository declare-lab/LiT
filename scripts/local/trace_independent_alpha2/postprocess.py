"""Run after training; independently evaluate own models and fixed merge scales."""
import hashlib,itertools,json,os,shutil,subprocess,sys,time
from pathlib import Path
import torch
from scripts.local.tools import trace_compact_checkpoints as compact

ROOT=Path(__file__).resolve().parents[3];PY=ROOT/'.venv/bin/python'
SCRIPT=Path(__file__).resolve().parent
def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)
def env(gpu):
    return dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),CUDA_HOME='/usr/local/cuda-12.9',TRITON_LIBCUDA_PATH='/usr/local/nvidia/lib64',OMP_NUM_THREADS='2',PYTHONPATH=str(ROOT),TOKENIZERS_PARALLELISM='false',PYTHONUNBUFFERED='1')
def run(cmd,log,gpu=''):
    with log.open('a') as f:subprocess.run(cmd,cwd=ROOT,env=env(gpu),stdout=f,stderr=subprocess.STDOUT,check=True)
def group(jobs):
    procs=[]
    try:
        for cmd,log,gpu in jobs:
            log.parent.mkdir(parents=True,exist_ok=True)
            with log.open('a') as f:procs.append(subprocess.Popen(cmd,cwd=ROOT,env=env(gpu),stdout=f,stderr=subprocess.STDOUT))
        while any(p.poll() is None for p in procs):
            assert all(p.poll() in [None,0] for p in procs),'Evaluation worker failed'
            time.sleep(5)
        assert all(p.returncode==0 for p in procs)
    finally:
        for p in procs:
            if p.poll() is None:p.terminate()
def build(seq,path,scale,indices,log):
    run([str(PY),'-m','scripts.local.trace_independent_alpha2.build_merge',str(seq),str(path),str(scale),*map(str,indices)],log)
def evaluate(model,dest,data,tasks,gpus):
    group([([str(PY),'-m','scripts.local.trace_independent.evaluate',str(model),str(dest),str(data),str(g),*tasks[i::len(gpus)]],dest/f'gpu{g}.log',g) for i,g in enumerate(gpus) if tasks[i::len(gpus)]])
def audit_initializations(out,job):
    seq=Path(job['sequence']);states=[];digests=[]
    for k in range(8):
        folder=seq.parent/f'{seq.name}-round{k}';audit=json.loads((folder/'independence_audit.json').read_text())
        assert all(x['base_check']['bitwise_equal_to_saved_export'] and x['optimizer']['fresh_optimizer'] for x in audit['ranks'])
        hashes={x['signature']['sha256'] for x in audit['ranks']};assert len(hashes)==1
        digests.append(next(iter(hashes)));states.append(torch.load(folder/'initialization.pt',map_location='cpu',weights_only=True))
    assert len(set(digests))==8
    overlaps=[]
    if job['method']=='delta':
        for a,b in itertools.combinations(range(8),2):
            overlap=total=0
            for n,x in states[a].items():
                y=states[b][n];positions=torch.searchsorted(x,y).clamp_max(len(x)-1)
                overlap+=int((x[positions]==y).sum());total+=len(y);assert not torch.equal(x,y)
            overlaps.append(dict(task_a=job['tasks'][a],task_b=job['tasks'][b],overlap=overlap,total=total,fraction=overlap/total))
    write(out/f"{job['method']}.initialization_audit.json",dict(distinct_task_hashes=digests,original_base_verified_each_task=True,pairwise_support_overlap=overlaps))
def main():
    out=Path(sys.argv[1]);method=sys.argv[2];plan=json.loads((out/'plan.json').read_text())
    job=next(j for j in plan['jobs'] if j['method']==method);seq=Path(job['sequence']);gpus=job['gpus'];tasks=job['tasks'];data=job['data']
    torch.set_num_threads(2);audit_initializations(out,job)
    temporary=out/'temporary_models'/method;temporary.mkdir(parents=True,exist_ok=True)
    # Original base once, on the LoRA group's devices; no fabricated adapter head.
    if method=='lora':
        write(out/f'{method}.eval_status.json',dict(phase='base_evaluation'))
        reference=Path(plan['comparison_reference'])/'evaluation/base/original'
        assert len(list(reference.glob('gpu*.complete.json')))==4
        dest=out/'evaluation/base/original';dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copytree(reference,dest)
    # Four independent own models in parallel, each measured on its own task.
    for start in [0,4]:
        jobs=[];paths=[]
        for k,g in zip(range(start,start+4),gpus):
            path=temporary/f'own{k}';build(seq,path,1.,[k],out/f'{method}.build.log');paths.append(path)
            dest=out/'evaluation'/method/'own'
            jobs.append(([str(PY),'-m','scripts.local.trace_independent.evaluate',str(path),str(dest),str(data),str(g),tasks[k]],out/f'{method}.own{k}.log',g))
        write(out/f'{method}.eval_status.json',dict(phase='own_evaluation',task_indices=list(range(start,start+4))))
        group(jobs)
        for k,path in zip(range(start,start+4),paths):
            dest=out/'merge_audits'/method;dest.mkdir(parents=True,exist_ok=True)
            shutil.copy2(path/'merge_audit.json',dest/f'own{k}.json');shutil.rmtree(path)
    for scale in plan['merge_scales']:
        case=f'all_sum_{scale}';path=temporary/case
        write(out/f'{method}.eval_status.json',dict(phase='merged_evaluation',scale=scale))
        build(seq,path,scale,list(range(8)),out/f'{method}.build.log')
        evaluate(path,out/'evaluation'/method/case,data,tasks,gpus)
        dest=out/'merge_audits'/method;dest.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path/'merge_audit.json',dest/f'{case}.json');shutil.rmtree(path)
    # Lossless archive verification precedes removal of temporary trainer HF exports.
    write(out/f'{method}.eval_status.json',dict(phase='packing'))
    for k in range(8):
        folder=seq.parent/f'{seq.name}-round{k}'
        proof=compact.pack(folder) if method=='lora' else compact.pack_delta(folder,job['model'])
        write(folder/'archive_complete.json',proof);compact.prune(folder)
    write(out/f'{method}.eval_complete.json',dict(tasks=8,scales=plan['merge_scales'],utc=time.time()))
    write(out/f'{method}.eval_status.json',dict(phase='completed'))

if __name__=='__main__':main()

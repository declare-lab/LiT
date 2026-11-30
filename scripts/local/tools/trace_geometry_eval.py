"""FP32 effective-weight direction interventions on fixed, clean validation samples."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from safetensors.torch import load_file

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/'runs/trace-8b-meetingbank-py150-geometry-20261124'
BASE = ROOT/'model/Qwen3-8B-Base'
CACHE = Path('/dev/shm/trace-geometry-qwen3-8b-20261124')
STEPS = [1, 50, 100, 150, 195]
TASKS = ['MeetingBank', 'Py150']


def write(path, value):
    path = Path(path); path.parent.mkdir(exist_ok=True, parents=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n'); tmp.replace(path)


def snap(method, step, side):
    return load_file(str(OUT/method/'snapshots'/f'{step:03d}_{side}.safetensors'))


def modules(s, method):
    suffix = '.A' if method == 'lora' else '.v'
    return sorted(k.removesuffix(suffix) for k in s if k.endswith(suffix))


def factors(before, after, name):
    # Exact difference of two rank-one products, including the cross term.
    b = torch.cat([2*after[name+'.B'].double(), -2*before[name+'.B'].double()], dim=1)
    a = torch.cat([after[name+'.A'].double(), before[name+'.A'].double()], dim=0)
    return b, a


def norm_of_step(method, step):
    before, after = snap(method,step,'before'), snap(method,step,'after')
    squares = []
    for name in modules(before,method):
        if method == 'lora':
            b,a = factors(before,after,name)
            val = ((b.T@b)*(a@a.T)).sum().item()
            assert val > -1e-12
            squares.append(max(val,0.))
        else:
            assert torch.equal(before[name+'.idx'],after[name+'.idx'])
            squares.append((after[name+'.v'].double()-before[name+'.v'].double()).square().sum().item())
    return float(np.sqrt(sum(squares)))


def prepare_samples():
    from transformers import AutoTokenizer
    torch.set_num_threads(2)
    tokenizer = AutoTokenizer.from_pretrained(BASE,local_files_only=True)
    raw = ROOT/'data/raw/trace/TRACE-Benchmark/LLM-CL-Benchmark_5000'
    def clip_prompt(text):
        ids=tokenizer.encode(text,add_special_tokens=False)
        return text if len(ids)<=1024 else tokenizer.decode(ids[:128]+ids[-896:])
    samples=[]; provenance=[]
    for task in TASKS:
        splits={s:json.loads((raw/task/f'{s}.json').read_text()) for s in ['train','eval','test']}
        norm=lambda x:' '.join(x.split())
        forbidden={norm(clip_prompt(r['prompt'])) for s in ['train','test'] for r in splits[s]}
        seen=set(); candidates=[]
        for index,row in enumerate(splits['eval']):
            prompt=clip_prompt(row['prompt']); key=norm(prompt)
            if key in forbidden or key in seen:continue
            seen.add(key)
            p=tokenizer.encode(prompt,add_special_tokens=False)
            a=tokenizer.encode(row['answer'],add_special_tokens=False)[:512]
            if not p or not a:continue
            candidates.append(dict(task=task,index=index,tokens=p+a,prompt_length=len(p),answer_tokens=len(a)))
        chosen=random.Random(42).sample(candidates,256)
        samples.extend(chosen)
        provenance.append(dict(task=task,clean_candidates=len(candidates),sampled=256,
                               source=str(raw/task/'eval.json'),sha256=hashlib.sha256((raw/task/'eval.json').read_bytes()).hexdigest()))
    write(OUT/'probe_samples.json',samples)
    write(OUT/'probe_sample_provenance.json',provenance)
    return provenance


def prepare():
    torch.set_num_threads(2)
    if (OUT/'probe_samples.json').exists() and (OUT/'probe_sample_provenance.json').exists():
        provenance=json.loads((OUT/'probe_sample_provenance.json').read_text())
        samples=json.loads((OUT/'probe_samples.json').read_text())
        assert all(sum(r['task']==t for r in samples)==256 for t in TASKS)
        for row in provenance:
            assert hashlib.sha256(Path(row['source']).read_bytes()).hexdigest()==row['sha256']
    else:
        provenance=prepare_samples()
    norms={m:{str(s):norm_of_step(m,s) for s in STEPS} for m in ['lora','delta']}
    quantization=[]
    for step in STEPS:
        before,after=snap('delta',step,'before'),snap('delta',step,'after')
        raw2=rounded2=dot=0.;zero=total=0
        for name in modules(before,'delta'):
            base=before[name+'.base']
            raw=(after[name+'.v']-before[name+'.v']).double()
            executed=((base+after[name+'.v']).bfloat16().float()-(base+before[name+'.v']).bfloat16().float()).double()
            raw2+=float(raw.square().sum());rounded2+=float(executed.square().sum());dot+=float((raw*executed).sum())
            zero+=int(((raw!=0)&(executed==0)).sum());total+=int((raw!=0).sum())
        quantization.append(dict(step=step,continuous_norm=raw2**.5,bf16_merged_norm=rounded2**.5,
                                 cosine=dot/(raw2*rounded2)**.5 if raw2*rounded2 else None,changed_values_rounded_to_zero=zero,total_changed_values=total))
    write(OUT/'delta_bf16_update_audit.json',quantization)
    rho=float(np.median([v for n in norms.values() for v in n.values()]))
    assert rho>0 and np.isfinite(rho)
    # Both replay lanes must consume exactly the same ordered training tokens/masks.
    batches=[]
    replay=[]
    for method in ['lora','delta']:
        rows=[json.loads(x) for x in (OUT/method/'batches.jsonl').read_text().splitlines()]
        assert len(rows)==195 and all(r['count']==128 for r in rows)
        batches.append(rows)
        lane=json.loads((OUT/method/'plan.json').read_text())
        histories=[]
        for folder in [Path(lane['historical_next_round']),OUT/method]:
            metrics=[json.loads(x) for x in (folder/'metrics.jsonl').read_text().splitlines()]
            metrics=[r for r in metrics if 'train/loss' in r]
            assert len(metrics)==195 and all(np.isfinite(r['train/loss']) for r in metrics)
            assert all(r['train/global_batch_size']==128 and r['train/lr-pg_0']==float(lane['lr']) for r in metrics)
            histories.append(metrics)
        diff=np.array([a['train/loss']-b['train/loss'] for a,b in zip(*histories,strict=True)])
        replay.append(dict(method=method,first_loss_historical=histories[0][0]['train/loss'],
            first_loss_replay=histories[1][0]['train/loss'],max_absolute_training_loss_difference=float(abs(diff).max()),
            mean_absolute_training_loss_difference=float(abs(diff).mean()),updates=195))
    assert batches[0]==batches[1]
    write(OUT/'training_replay_audit.json',replay)
    config=dict(norms=norms,rho0=rho,multipliers=[-1.,-.5,-.25,0.,.25,.5,1.],
                tasks=TASKS,steps=STEPS,precision='float32; TF32 disabled',seed=42,
                definition='Continuous effective weights: original BF16 base promoted to FP32 plus adapter in FP32. Single-step direction from actual saved model adapter before/after optimizer step.',
                samples=provenance,paired_training_batches_identical=True,
                aggregation='Sum answer-content NLL / sum answer-content tokens; EOS excluded; max 512 answer tokens.',
                normalization='One global Frobenius norm over all 252 target projections; no per-layer renormalization.')
    write(OUT/'probe_plan.json',config)
    jobs=OUT/'jobs';jobs.mkdir(exist_ok=True)
    for step in STEPS:
        for ref in ['lora','delta']:
            for direction in ['lora','delta']:
                write(jobs/f'{step:03d}_{ref}_{direction}.json',dict(step=step,reference=ref,direction=direction))
    print(json.dumps(config,indent=2),flush=True)


class Probe:
    def __init__(self):
        from transformers import AutoModelForCausalLM
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.set_float32_matmul_precision('highest')
        model_path=CACHE if (CACHE/'geometry_cache_verified.json').exists() else BASE
        self.model=AutoModelForCausalLM.from_pretrained(model_path,torch_dtype=torch.float32,
                      device_map={'':'cuda:0'},attn_implementation='sdpa',local_files_only=True).eval()
        self.model.requires_grad_(False)
        self.weights=dict(self.model.named_parameters())
        names=modules(snap('lora',0,'initial'),'lora')
        self.base={name:self.weights[name+'.weight'].detach().clone() for name in names}
        assert len(names)==252
        sparse=snap('delta',0,'initial')
        for name,weight in self.base.items():
            assert weight.dtype==torch.float32
            assert torch.equal(weight.view(-1)[sparse[name+'.idx'].cuda()].cpu(),sparse[name+'.base']),name
        self.samples=json.loads((OUT/'probe_samples.json').read_text())
        self.plan=json.loads((OUT/'probe_plan.json').read_text())

    @torch.inference_mode()
    def apply(self,ref,refmethod,before,after,direction,scale):
        squared=0.
        for name,base in self.base.items():
            w=self.weights[name+'.weight']
            w.copy_(base)
            if refmethod=='lora':
                w.addmm_(ref[name+'.B'].cuda(),ref[name+'.A'].cuda(),alpha=2.)
            else:
                w.view(-1).index_add_(0,ref[name+'.idx'].cuda(),ref[name+'.v'].cuda())
            if scale:
                reference=w.clone()
                if direction=='lora':
                    # Compute delta before adding to avoid subtracting two large base weights.
                    delta=2*(after[name+'.B'].cuda()@after[name+'.A'].cuda()-before[name+'.B'].cuda()@before[name+'.A'].cuda())
                    w.add_(delta,alpha=scale)
                else:
                    delta=(after[name+'.v']-before[name+'.v']).cuda()*scale
                    w.view(-1).index_add_(0,before[name+'.idx'].cuda(),delta)
                squared+=float((w-reference).square().sum(dtype=torch.float64))
                del reference
        return squared**.5

    @torch.inference_mode()
    def losses(self,limit=None):
        records=[]
        # Length-sorted batches reduce padding; IDs retain original paired identity.
        chosen=self.samples if limit is None else [r for t in TASKS for r in [s for s in self.samples if s['task']==t][:limit]]
        ordered=sorted(chosen,key=lambda r:len(r['tokens']))
        for start in range(0,len(ordered),4):
            batch=ordered[start:start+4];length=max(len(r['tokens']) for r in batch)
            ids=torch.zeros((len(batch),length),dtype=torch.long,device='cuda')
            mask=torch.zeros_like(ids)
            for i,r in enumerate(batch):
                ids[i,:len(r['tokens'])]=torch.tensor(r['tokens'],device='cuda')
                mask[i,:len(r['tokens'])]=1
            hidden=self.model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
            for i,r in enumerate(batch):
                first=r['prompt_length'];end=len(r['tokens']);total=0.
                for pos in range(first,end,128):
                    stop=min(end,pos+128)
                    logits=self.model.lm_head(hidden[i,pos-1:stop-1])
                    nll=torch.nn.functional.cross_entropy(logits,ids[i,pos:stop],reduction='sum')
                    total+=float(nll)
                records.append(dict(task=r['task'],index=r['index'],nll_sum=total,tokens=end-first))
            del hidden
        return sorted(records,key=lambda r:(r['task'],r['index']))

    def run_job(self,job):
        step,refmethod,direction=job['step'],job['reference'],job['direction']
        ref=snap(refmethod,step,'before');before=snap(direction,step,'before');after=snap(direction,step,'after')
        norm=self.plan['norms'][direction][str(step)]
        result=dict(job=job,rho0=self.plan['rho0'],direction_norm=norm,measurements=[])
        start=time.monotonic()
        for mult in [0.,-.25,.25,-.5,.5,-1.,1.]:
            rho=mult*self.plan['rho0']
            applied=self.apply(ref,refmethod,before,after,direction,rho/norm)
            assert not rho or abs(applied/abs(rho)-1)<.005,(applied,rho)
            rows=self.losses()
            means={t:sum(r['nll_sum'] for r in rows if r['task']==t)/sum(r['tokens'] for r in rows if r['task']==t) for t in TASKS}
            result['measurements'].append(dict(multiplier=mult,rho=rho,applied_norm=applied,mean_nll=means,examples=rows))
            result['seconds']=time.monotonic()-start
            write(OUT/'results'/f'{step:03d}_{refmethod}_{direction}.json',result)
        # Exact restoration and deterministic repeated baseline on a small paired subset.
        self.apply(ref,refmethod,before,after,direction,0.)
        check=self.losses(limit=4)
        lookup={(r['task'],r['index']):r for r in result['measurements'][0]['examples']}
        error=max(abs(r['nll_sum']/r['tokens']-lookup[r['task'],r['index']]['nll_sum']/r['tokens']) for r in check)
        result['repeat_baseline_max_nll_error']=error
        assert error<2e-5,error
        result['complete']=True
        write(OUT/'results'/f'{step:03d}_{refmethod}_{direction}.json',result)


def worker():
    probe=Probe()
    paths=[OUT/'jobs'/f'{step:03d}_{ref}_{direction}.json'
           for step in STEPS for ref in ['lora','delta'] for direction in ['lora','delta']]
    for path in paths:
        result=OUT/'results'/path.name
        if result.exists() and json.loads(result.read_text()).get('complete'):continue
        try:path.with_suffix('.claim').mkdir()
        except FileExistsError:continue
        try:
            write(path.with_suffix('.worker.json'),dict(pid=os.getpid(),gpu=os.environ.get('CUDA_VISIBLE_DEVICES')))
            probe.run_job(json.loads(path.read_text()))
        except BaseException:
            import traceback
            write(path.with_suffix('.failed.json'),dict(traceback=traceback.format_exc()))
            raise


def smoke():
    probe=Probe();records=[];started=time.monotonic()
    for reference in ['lora','delta']:
        ref=snap(reference,1,'before')
        for direction in ['lora','delta']:
            before=snap(direction,1,'before');after=snap(direction,1,'after')
            norm=probe.plan['norms'][direction]['1']
            for multiplier in [0.,-.25,.25]:
                rho=multiplier*probe.plan['rho0']
                applied=probe.apply(ref,reference,before,after,direction,rho/norm)
                assert not rho or abs(applied/abs(rho)-1)<.005,(applied,rho)
                rows=probe.losses(limit=8)
                assert all(np.isfinite(r['nll_sum']) for r in rows)
                records.append(dict(reference=reference,direction=direction,multiplier=multiplier,
                                    applied_norm=applied,examples=rows))
    for reference in ['lora','delta']:
        pair=[r for r in records if r['reference']==reference and r['multiplier']==0.]
        assert pair[0]['examples']==pair[1]['examples'],'Repeated reference loss changed'
    write(OUT/'probe_smoke.json',dict(complete=True,seconds=time.monotonic()-started,records=records))


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','worker','smoke'])
    args=parser.parse_args()
    {'prepare':prepare,'worker':worker,'smoke':smoke}[args.command]()

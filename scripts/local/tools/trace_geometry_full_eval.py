"""Extend the completed PEFT geometry experiment with all-parameter Full FT."""
import argparse
import json
import os
import time
from pathlib import Path
import numpy as np
import torch
from safetensors import safe_open
from scripts.local.tools import trace_geometry_eval as original

ROOT=original.ROOT
OLD=original.OUT
OUT=Path(os.environ.get('GEOMETRY_FULL_RUN',str(ROOT/'runs/trace-8b-meetingbank-py150-geometry-full-20261124')))
original.OUT=OUT
STEPS=original.STEPS
METHODS=['lora','delta','full']
write=original.write
from scripts.local.tools.trace_geometry_full_cache import resolve as full_path, stage as stage_full_cache
_original_snap=original.snap
def snap(method,step,side):
    if method=='full':
        from safetensors.torch import load_file
        return load_file(str(full_path(original.OUT/method/'snapshots'/f'{step:03d}_{side}.safetensors')))
    return _original_snap(method,step,side)
original.snap=snap


def job_paths():
    return [OUT/'jobs'/f'{s:03d}_{r}_{d}.json' for s in STEPS for r in METHODS for d in METHODS]


def prepare():
    torch.set_num_threads(4)
    stage_full_cache(OUT)
    plan=json.loads((OLD/'probe_plan.json').read_text())
    norms={}
    for step in STEPS:
        before=snap('full',step,'before');after=snap('full',step,'after')
        assert before.keys()==after.keys()
        total=0.
        for key in before:
            delta=after[key].float()-before[key].float()
            total+=float(delta.square().sum(dtype=torch.float64))
        norms[str(step)]=total**.5
        write(OUT/'norm_progress.json',dict(norms=norms))
        assert np.isfinite(total) and total>0
        del before,after
    batches=[json.loads(x) for x in (OUT/'full/batches.jsonl').read_text().splitlines()]
    old=[json.loads(x) for x in (OLD/'lora/batches.jsonl').read_text().splitlines()]
    assert len(batches)==780 and batches[-195:]==old
    metrics=[json.loads(x) for x in (OUT/'full/round3/metrics.jsonl').read_text().splitlines()]
    metrics=[r for r in metrics if 'train/loss' in r]
    assert len(metrics)==195
    full_config=json.loads((OUT/'full/plan.json').read_text())
    assert all(np.isfinite(r['train/loss']) and r['train/lr-pg_0']==float(full_config['lr']) and r['train/global_batch_size']==128 for r in metrics)
    plan['norms']['full']=norms
    plan.update(methods=METHODS,full_lr=full_config['lr'],normalization='Global Frobenius norm over ALL model weights; PEFT directions are zero outside their 252 projections.',
        full_definition='Full reference and step direction use saved BF16 executed weights promoted to FP32. PEFT uses continuous effective adapter weights, as in the completed study; precision distinction limits causal interpretation.',
        full_parameters=8190735360,full_parameter_matched=False,
        rho_basis='Unchanged common radius from completed LoRA/LiT study; do not reselect after adding Full.',
        full_py150_training_batches_identical=True)
    write(OUT/'probe_plan.json',plan)
    for path in job_paths():
        step,ref,direction=path.stem.split('_')
        write(path,dict(step=int(step),reference=ref,direction=direction))


class Probe(original.Probe):
    def __init__(self):
        super().__init__()
        self.targets=set(self.base)
        for key,weight in self.weights.items():
            assert key.endswith('.weight'),key
            name=key.removesuffix('.weight')
            if name not in self.base:self.base[name]=weight.detach().clone()
        assert sum(w.numel() for w in self.base.values())==8190735360

    @torch.inference_mode()
    def apply(self,ref,refmethod,before,after,direction,scale):
        squared=0.
        if refmethod=='full':assert set(ref)==set(self.weights)
        if direction=='full':assert set(before)==set(after)==set(self.weights)
        for name,base in self.base.items():
            key=name+'.weight';w=self.weights[key]
            if refmethod=='full':w.copy_(ref[key].to(device=w.device))
            else:
                w.copy_(base)
                if name in self.targets:
                    if refmethod=='lora':w.addmm_(ref[name+'.B'].cuda(),ref[name+'.A'].cuda(),alpha=2.)
                    else:w.view(-1).index_add_(0,ref[name+'.idx'].cuda(),ref[name+'.v'].cuda())
            if not scale or (direction!='full' and name not in self.targets):continue
            reference=w.clone()
            if direction=='full':
                delta=after[key].cuda().float()-before[key].cuda().float()
                w.add_(delta,alpha=scale)
            elif direction=='lora':
                delta=2*(after[name+'.B'].cuda()@after[name+'.A'].cuda()-before[name+'.B'].cuda()@before[name+'.A'].cuda())
                w.add_(delta,alpha=scale)
            else:
                delta=(after[name+'.v']-before[name+'.v']).cuda()*scale
                w.view(-1).index_add_(0,before[name+'.idx'].cuda(),delta)
            squared+=float((w-reference).square().sum(dtype=torch.float64))
            del reference,delta
        return squared**.5


def worker():
    probe=Probe()
    for path in job_paths():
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
    for reference in METHODS:
        ref=snap(reference,1,'before');baselines=[]
        for direction in METHODS:
            before=snap(direction,1,'before');after=snap(direction,1,'after')
            norm=probe.plan['norms'][direction]['1']
            for multiplier in [0.,-.25,.25]:
                rho=multiplier*probe.plan['rho0']
                applied=probe.apply(ref,reference,before,after,direction,rho/norm)
                assert not rho or abs(applied/abs(rho)-1)<.005,(applied,rho)
                rows=probe.losses(limit=4)
                assert all(np.isfinite(r['nll_sum']) for r in rows)
                if multiplier==0:baselines.append(rows)
                records.append(dict(reference=reference,direction=direction,multiplier=multiplier,applied_norm=applied,examples=rows))
                write(OUT/'probe_smoke_progress.json',dict(conditions=len(records),total=27,reference=reference,direction=direction,multiplier=multiplier,seconds=time.monotonic()-started))
            del before,after
        assert baselines[0]==baselines[1]==baselines[2]
        # Baseline agreement with the old jobs verifies that result reuse is valid.
        if reference!='full':
            old=json.loads((OLD/'results'/f'001_{reference}_lora.json').read_text())
            lookup={(r['task'],r['index']):r for r in old['measurements'][0]['examples']}
            error=max(abs(r['nll_sum']/r['tokens']-lookup[r['task'],r['index']]['nll_sum']/r['tokens']) for r in baselines[0])
            assert error<2e-5,error
    write(OUT/'probe_smoke.json',dict(complete=True,seconds=time.monotonic()-started,records=records))


def spectra():
    torch.set_num_threads(2)
    results=json.loads((OLD/'spectra.json').read_text())
    with safe_open(str(full_path(OUT/'full/snapshots/000_initial.safetensors')),framework='pt',device='cpu') as initial:
        for step in STEPS:
            with safe_open(str(full_path(OUT/f'full/snapshots/{step:03d}_after.safetensors')),framework='pt',device='cpu') as after:
                for layer in [0,17,35]:
                    for projection in ['self_attn.q_proj','mlp.down_proj']:
                        key=f'model.layers.{layer}.{projection}.weight'
                        matrix=after.get_tensor(key).cuda().double()-initial.get_tensor(key).cuda().double()
                        energy=float(matrix.square().sum())
                        # Exact singular values; only the leading 64 are retained in the artifact.
                        singular=torch.linalg.svdvals(matrix)
                        s=singular[:64].cpu().numpy()
                        assert energy>0 and np.isfinite(s).all()
                        relative_error=abs(float(singular.square().sum())/energy-1)
                        assert relative_error<1e-8,relative_error
                        results.append(dict(method='full',step=step,layer=layer,projection=projection,
                            frobenius_norm=energy**.5,stable_rank=energy/s[0]**2,singular_values=s.tolist(),
                            cumulative_energy=(np.cumsum(s*s)/energy).tolist(),top64_tail_energy=max(0.,1-float(np.sum(s*s)/energy)),
                            svd_energy_relative_error=relative_error))
                        del matrix,singular
    assert len(results)==90
    write(OUT/'spectra.json',results)


def report():
    from scripts.local.tools import trace_geometry_report
    trace_geometry_report.OUT=OUT
    trace_geometry_report.aggregate()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=['prepare','worker','smoke','spectra','report'])
    globals()[parser.parse_args().command]()

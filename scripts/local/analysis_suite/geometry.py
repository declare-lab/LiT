"""Three-method geometry on memorized SimpleQA, with common samples and radii."""
import argparse,hashlib,json,os,random,time,csv
from pathlib import Path
import numpy as np
import torch
from safetensors.torch import load_file
from scripts.local.trace_pipeline.common import ROOT,read,write
from scripts.local.tools import trace_geometry_full_eval as full
original=full.original
SUITE=Path(os.environ.get('SQA_SUITE_OUT',ROOT/'runs/simpleqa-full-geometry-and-trace-budgets-20261124'))
SMOKE=os.environ.get('SQA_ANALYSIS_SMOKE')=='1'
OUT=SUITE/('smoke_geometry' if SMOKE else 'geometry')
STEPS=[1] if SMOKE else read(SUITE/'plan.json')['simpleqa'][0]['points']
METHODS=['lora','delta','full']
TASKS=['SimpleQA']
CACHE=Path('/tmp')/(SUITE.name+('-smoke' if SMOKE else '')+'-weights')

def source(method):return SUITE/('smoke' if SMOKE else 'training')/f'simpleqa-{method}'
def snap(method,step,side):
    p=source(method)/'snapshots'/f'{step:03d}_{side}.safetensors'
    if method=='full':
        local=CACHE/p.name;proof=read(local.with_suffix('.cache.json'))
        assert proof['source']==str(p) and proof['source_mtime_ns']==p.stat().st_mtime_ns and proof['size']==local.stat().st_size
        p=local
    return load_file(str(p))
# These changes are confined to this isolated process; running TRACE tools are unchanged.
original.OUT=full.OUT=OUT
original.STEPS=full.STEPS=STEPS
original.TASKS=TASKS
original.snap=full.snap=snap

def cache_full():
    CACHE.mkdir(exist_ok=True)
    for p in sorted((source('full')/'snapshots').glob('*.safetensors')):
        dest=CACHE/p.name;proof=dest.with_suffix('.cache.json');st=p.stat()
        if proof.exists() and dest.exists():
            r=read(proof)
            if r['source']==str(p) and r['source_mtime_ns']==st.st_mtime_ns and r['size']==dest.stat().st_size:continue
        tmp=dest.with_suffix('.tmp');h=hashlib.sha256()
        with p.open('rb',buffering=0) as a,tmp.open('wb',buffering=0) as b:
            while chunk:=a.read(32*1024*1024):b.write(chunk);h.update(chunk)
        check=hashlib.sha256()
        with tmp.open('rb') as f:
            while chunk:=f.read(32*1024*1024):check.update(chunk)
        assert h.digest()==check.digest() and p.stat().st_mtime_ns==st.st_mtime_ns
        tmp.replace(dest);write(proof,dict(source=str(p),source_mtime_ns=st.st_mtime_ns,size=st.st_size,sha256=h.hexdigest()))
        write(OUT/'cache_progress.json',dict(last=p.name,utc=time.time()))

def prepare():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(4)
    if (OUT/'probe_plan.json').exists():return
    for method in METHODS:
        assert read(source(method)/'complete.json')['smoke_only']==SMOKE
    cache_full()
    from transformers import AutoTokenizer
    tokenizer=AutoTokenizer.from_pretrained(original.BASE,local_files_only=True)
    data=Path(read(SUITE/'plan.json')['simpleqa_data'])/'round0/test.jsonl'
    rows=[json.loads(x) for x in data.read_text().splitlines()]
    chosen=random.Random(42).sample(rows,256);samples=[]
    for r in chosen:
        p=tokenizer.encode(r['messages'][0]['content'],add_special_tokens=False)
        a=tokenizer.encode(r['messages'][1]['content'],add_special_tokens=False)
        assert p and a
        samples.append(dict(task='SimpleQA',index=r['id'],tokens=p+a,prompt_length=len(p),answer_tokens=len(a)))
    write(OUT/'probe_samples.json',samples)
    batches=[[json.loads(x) for x in (source(m)/'batches.jsonl').read_text().splitlines()] for m in METHODS]
    assert batches[0]==batches[1]==batches[2]
    assert len(batches[0])==(1 if SMOKE else 169)
    norms={m:{} for m in METHODS}
    for m in METHODS:
        for s in STEPS:
            if m!='full':norms[m][str(s)]=original.norm_of_step(m,s)
            else:
                b,a=snap(m,s,'before'),snap(m,s,'after')
                total=0.
                for k in b:
                    d=a[k].float()-b[k].float();total+=float(d.square().sum(dtype=torch.float64))
                norms[m][str(s)]=total**.5;del a,b
            assert np.isfinite(norms[m][str(s)]) and norms[m][str(s)]>0
            write(OUT/'norm_progress.json',norms)
    rho=float(np.median([v for n in norms.values() for v in n.values()]))
    plan=dict(norms=norms,rho0=rho,steps=STEPS,methods=METHODS,tasks=TASKS,samples=256,training_questions=4326,epochs=5,smoke_only=SMOKE,paired_training_batches_identical=True,metric='Answer-content token NLL, EOS excluded. Samples drawn from memorized training questions; no held-out/generalization claim.',normalization='One global Frobenius norm over all model parameters; adapter directions zero outside target projections.',precision='Reference/evaluation FP32 no TF32. Full uses executed BF16 weight differences; PEFT uses continuous adapter effective weights. This precision distinction limits causal conclusions.',source_sha256=hashlib.sha256(data.read_bytes()).hexdigest())
    write(OUT/'probe_plan.json',plan)
    for s in STEPS:
        for r in METHODS:
            for d in METHODS:write(OUT/'jobs'/f'{s:03d}_{r}_{d}.json',dict(step=s,reference=r,direction=d))

def smoke():
    probe=full.Probe();records=[]
    for reference in METHODS:
        ref=snap(reference,1,'before');zeros=[]
        for direction in METHODS:
            before,after=snap(direction,1,'before'),snap(direction,1,'after')
            norm=probe.plan['norms'][direction]['1']
            for mult in [0.,-.25,.25]:
                rho=mult*probe.plan['rho0'];applied=probe.apply(ref,reference,before,after,direction,rho/norm)
                assert not rho or abs(applied/abs(rho)-1)<.005,(applied,rho)
                values=probe.losses(limit=4)
                assert all(np.isfinite(r['nll_sum']) for r in values)
                if mult==0:zeros.append(values)
                records.append(dict(reference=reference,direction=direction,multiplier=mult,applied_norm=applied,examples=values))
                write(OUT/'probe_smoke_progress.json',dict(conditions=len(records),total=27))
            del before,after
        assert zeros[0]==zeros[1]==zeros[2],'Zero perturbation changed reference loss'
    write(OUT/'probe_smoke.json',dict(complete=True,conditions=records))

def spectra():
    from scripts.local.tools import trace_geometry_report as report
    report.OUT=OUT;report.STEPS=STEPS;report.snap=snap
    report.spectra();results=read(OUT/'spectra.json')
    torch.set_num_threads(2)
    initial=snap('full',0,'initial')
    for step in STEPS:
        after=snap('full',step,'after')
        for layer in [0,17,35]:
            for proj in ['self_attn.q_proj','mlp.down_proj']:
                key=f'model.layers.{layer}.{proj}.weight'
                d=after[key].cuda().double()-initial[key].cuda().double()
                energy=float(d.square().sum());s=torch.linalg.svdvals(d)
                assert energy>0 and abs(float(s.square().sum())/energy-1)<1e-8
                v=s[:64].cpu().numpy()
                results.append(dict(method='full',step=step,layer=layer,projection=proj,stable_rank=energy/v[0]**2,frobenius_norm=energy**.5,singular_values=v.tolist(),cumulative_energy=(np.cumsum(v*v)/energy).tolist(),top64_tail_energy=max(0.,1-float(np.sum(v*v)/energy))))
                write(OUT/'spectra.json',results)
        del after

def directions():
    from scripts.local.tools.trace_geometry_directions import direction,inner
    torch.set_num_threads(4);records=[]
    for method in METHODS:
        for mode in ['optimizer_step','stage_increment']:
            previous=None;pa=None;pn=None;ps=0
            for step in STEPS:
                a=snap(method,step,'after')
                b=snap(method,step,'before') if mode=='optimizer_step' else (pa if pa is not None else snap(method,0,'initial'))
                d=direction(method,b,a);n=max(inner(method,d,d),0)**.5
                assert n>0 and np.isfinite(n)
                if previous is not None:
                    cosine=inner(method,previous,d)/(pn*n);assert abs(cosine)<=1.000001
                    records.append(dict(method=method,mode=mode,previous_step=ps,step=step,cosine=float(np.clip(cosine,-1,1)),norm=n))
                previous=d;pn=n;ps=step;pa=a if mode=='stage_increment' else None
                del a,b
                write(OUT/'direction_progress.json',dict(method=method,mode=mode,step=step))
            del previous,pa,d
    write(OUT/'direction_changes.json',dict(rows=records,definition='Optimizer-step directions compare adjacent SAVED positions; stage increments are disjoint intervals between saved checkpoints.'))

def csv_save(path,rows):
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'pdf.fonttype':42,'font.family':'serif'})
    colors={'lora':'#DD8452','delta':'#4C72B0','full':'#55A868'};labels={'lora':'LoRA','delta':'LiT','full':'Full'}
    results=[read(p) for p in full.job_paths() for p in [OUT/'results'/p.name]]
    assert len(results)==len(STEPS)*9 and all(r['complete'] for r in results)
    plan=read(OUT/'probe_plan.json');records=[];curves=[]
    boot=np.random.default_rng(42).integers(0,256,(2000,256))
    for result in results:
        ms={x['multiplier']:x for x in result['measurements']}
        z=np.array([x['nll_sum'] for x in ms[0.]['examples']]);counts=np.array([x['tokens'] for x in ms[0.]['examples']])
        for m,v in ms.items():
            assert np.array_equal(counts,[x['tokens'] for x in v['examples']])
            diff=np.array([x['nll_sum'] for x in v['examples']])-z
            lo,hi=np.quantile(diff[boot].sum(1)/counts[boot].sum(1),[.025,.975])
            records.append(dict(**result['job'],multiplier=m,nll=v['mean_nll']['SimpleQA'],delta_nll=float(diff.sum()/counts.sum()),ci_low=float(lo),ci_high=float(hi),applied_norm=v['applied_norm']))
        for m in [.25,.5,1.]:
            h=m*plan['rho0'];z0=ms[0.]['mean_nll']['SimpleQA'];p=ms[m]['mean_nll']['SimpleQA'];n=ms[-m]['mean_nll']['SimpleQA']
            curves.append(dict(**result['job'],radius=h,multiplier=m,slope=(p-n)/(2*h),curvature=(p-2*z0+n)/h**2))
    for s in STEPS:
        for ref in METHODS:
            losses=[r['nll'] for r in records if r['step']==s and r['reference']==ref and r['multiplier']==0]
            assert len(losses)==3 and max(losses)-min(losses)<2e-5
    csv_save(OUT/'loss_changes.csv',records);csv_save(OUT/'directional_geometry.csv',curves)
    norms=[dict(method=m,step=int(s),norm=n) for m,ns in plan['norms'].items() for s,n in ns.items()];csv_save(OUT/'update_norms.csv',norms)
    figs=OUT/'figures';figs.mkdir(exist_ok=True)
    def save(fig,name):
        fig.tight_layout()
        for ext in ['pdf','png']:fig.savefig(figs/f'{name}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4))
    for m in METHODS:
        rows=[json.loads(x) for x in (source(m)/'round0/test_nll.jsonl').read_text().splitlines()]
        ax.plot([r['examples'] for r in rows],[r['test_nll'] for r in rows],color=colors[m],label=labels[m],marker='o')
    ax.set(xlabel='Training samples',ylabel='Memory NLL (including EOS)',title='SimpleQA: 4,224 evaluated training questions');ax.legend();save(fig,'simpleqa_memory_nll')
    fig,ax=plt.subplots(figsize=(6,4))
    for m in METHODS:
        rows=[r for r in norms if r['method']==m];ax.plot([r['step'] for r in rows],[r['norm'] for r in rows],color=colors[m],label=labels[m],marker='o')
    ax.set(xlabel='Training step',ylabel='Actual optimizer-step Frobenius norm',yscale='log');ax.legend();save(fig,'actual_update_norms')
    fig,axes=plt.subplots(3,len(STEPS),figsize=(3.4*len(STEPS),9),squeeze=False)
    for i,ref in enumerate(METHODS):
        for j,s in enumerate(STEPS):
            ax=axes[i,j]
            for m in METHODS:
                rr=sorted([r for r in records if r['reference']==ref and r['direction']==m and r['step']==s],key=lambda r:r['multiplier'])
                ax.plot([r['multiplier'] for r in rr],[r['delta_nll'] for r in rr],color=colors[m],label=labels[m],marker='o',ms=3)
                ax.fill_between([r['multiplier'] for r in rr],[r['ci_low'] for r in rr],[r['ci_high'] for r in rr],color=colors[m],alpha=.15)
            ax.set(title=f'{labels[ref]} reference, step {s}',xlabel='Signed radius / common radius',ylabel='SimpleQA NLL change');ax.axhline(0,color='gray',lw=.5)
    axes[0,0].legend();save(fig,'equal_norm_direction_loss')
    fig,axes=plt.subplots(1,3,figsize=(14,4))
    for ax,ref in zip(axes,METHODS):
        for m in METHODS:
            for mult,style in [(.25,':'),(.5,'--'),(1.,'-')]:
                rr=sorted([r for r in curves if r['reference']==ref and r['direction']==m and r['multiplier']==mult],key=lambda r:r['step'])
                ax.plot([r['step'] for r in rr],[r['curvature'] for r in rr],style,color=colors[m],label=f'{labels[m]}, {mult}')
        ax.set(title=f'{labels[ref]} reference',xlabel='Training step',ylabel='Directional curvature')
    axes[0].legend(fontsize=7);save(fig,'directional_curvature')
    spectrum=read(OUT/'spectra.json')
    for metric,name in [('stable_rank','update_stable_rank'),('cumulative_energy','update_singular_energy')]:
        fig,axes=plt.subplots(2,3,figsize=(13,7))
        for i,proj in enumerate(['self_attn.q_proj','mlp.down_proj']):
            for j,layer in enumerate([0,17,35]):
                ax=axes[i,j]
                for m in METHODS:
                    rr=sorted([r for r in spectrum if r['method']==m and r['projection']==proj and r['layer']==layer],key=lambda r:r['step'])
                    if metric=='stable_rank':ax.plot([r['step'] for r in rr],[r[metric] for r in rr],color=colors[m],marker='o',label=labels[m])
                    else:
                        for r,style in zip([rr[0],rr[len(rr)//2],rr[-1]],[':','--','-']):
                            v=r[metric];ax.plot(range(1,65),v+[v[-1]]*(64-len(v)),style,color=colors[m],label=f'{labels[m]}, step {r["step"]}')
                ax.set(title=f'Layer {layer} / {proj}',xlabel='Training step' if metric=='stable_rank' else 'Leading singular values',ylabel='Stable rank' if metric=='stable_rank' else 'Cumulative energy')
        axes[0,0].legend(fontsize=7);save(fig,name)
    changes=read(OUT/'direction_changes.json')['rows'];csv_save(OUT/'direction_changes.csv',changes)
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    for ax,mode in zip(axes,['optimizer_step','stage_increment']):
        for m in METHODS:
            rr=[r for r in changes if r['method']==m and r['mode']==mode]
            ax.plot([r['step'] for r in rr],[r['cosine'] for r in rr],color=colors[m],label=labels[m],marker='o')
        ax.set(title=mode.replace('_',' '),xlabel='Training step',ylabel='Direction cosine',ylim=(-1.03,1.03));ax.legend()
    save(fig,'update_direction_changes')
    write(OUT/'complete.json',dict(complete=True,jobs=len(results),samples=256,figures=str(figs),interpretation='Memory training geometry, not held-out generalization or cross-task forgetting.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('command',choices=['prepare','smoke','worker','spectra','directions','report'])
    command=p.parse_args().command
    if command=='worker':full.worker()
    else:globals()[command]()

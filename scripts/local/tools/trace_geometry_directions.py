"""Cosines between sampled optimizer steps and between successive stage increments."""
import csv
import numpy as np
import torch
from scripts.local.tools.trace_geometry_full_eval import OUT,STEPS,METHODS,snap,write,original


def direction(method,before,after):
    if method=='full':return {k:after[k].float()-before[k].float() for k in before}
    if method=='delta':
        assert all(torch.equal(before[n+'.idx'],after[n+'.idx']) for n in original.modules(before,method))
        return {n:after[n+'.v'].double()-before[n+'.v'].double() for n in original.modules(before,method)}
    return {n:original.factors(before,after,n) for n in original.modules(before,method)}


def inner(method,left,right):
    if method=='lora':return sum(float(((b1.T@b2)*(a1@a2.T)).sum()) for n,(b1,a1) in left.items() for b2,a2 in [right[n]])
    return sum(float((v*right[n]).sum(dtype=torch.float64)) for n,v in left.items())


def main():
    torch.set_num_threads(4);records=[]
    for method in METHODS:
        for mode in ['optimizer_step','stage_increment']:
            previous=None;previous_norm=None;previous_after=None;previous_step=0
            for step in STEPS:
                after=snap(method,step,'after')
                before=snap(method,step,'before') if mode=='optimizer_step' else (previous_after if previous_after is not None else snap(method,0,'initial'))
                current=direction(method,before,after);norm=max(inner(method,current,current),0)**.5
                assert norm>0 and np.isfinite(norm)
                if previous is not None:
                    cosine=inner(method,previous,current)/(previous_norm*norm)
                    assert np.isfinite(cosine) and abs(cosine)<=1.000001
                    records.append(dict(method=method,mode=mode,previous_step=previous_step,step=step,cosine=float(np.clip(cosine,-1,1)),previous_norm=previous_norm,norm=norm))
                previous=current;previous_norm=norm;previous_step=step
                previous_after=after if mode=='stage_increment' else None
                del before,after
                write(OUT/'direction_progress.json',dict(method=method,mode=mode,step=step,completed_pairs=len(records)))
            del previous,previous_after,current
    assert len(records)==24
    write(OUT/'direction_changes.json',dict(rows=records,definition='Global effective-weight cosine, zero outside PEFT targets. optimizer_step compares actual updates at adjacent SAVED positions, not consecutive minibatches. stage_increment compares increments over (0,1),(1,50),(50,100),(100,150),(150,195).'))
    with (OUT/'direction_changes.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'pdf.fonttype':42,'font.family':'serif'})
    fig,axes=plt.subplots(1,2,figsize=(11,4))
    colors={'lora':'#DD8452','delta':'#4C72B0','full':'#55A868'};labels={'lora':'LoRA','delta':'LiT','full':'Full'}
    for ax,mode,title in zip(axes,['optimizer_step','stage_increment'],['Sampled optimizer-step directions','Successive stage-increment directions'],strict=True):
        for m in METHODS:
            rows=[r for r in records if r['method']==m and r['mode']==mode]
            ax.plot([r['step'] for r in rows],[r['cosine'] for r in rows],marker='o',color=colors[m],label=labels[m])
        ax.set(title=title,xlabel='Py150 optimizer step',ylabel='Cosine similarity',ylim=(-1.03,1.03));ax.grid(alpha=.2);ax.legend(frameon=False)
    fig.tight_layout();folder=OUT/'figures';folder.mkdir(exist_ok=True)
    for ext in ['pdf','png']:fig.savefig(folder/f'update_direction_changes.{ext}',dpi=180,bbox_inches='tight')
    plt.close(fig)

if __name__=='__main__':main()

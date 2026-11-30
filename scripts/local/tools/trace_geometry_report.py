"""Spectral descriptions and paired loss/curvature plots; no assumed outcome."""
import csv
import json
from pathlib import Path
import numpy as np
import torch
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds

from scripts.local.tools.trace_geometry_eval import OUT, BASE, STEPS, TASKS, snap, factors, write


def csv_write(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)


def spectra():
    torch.set_num_threads(2)
    cfg=json.loads((BASE/'config.json').read_text())
    shapes={'self_attn.q_proj':(cfg['num_attention_heads']*cfg['head_dim'],cfg['hidden_size']),
            'mlp.down_proj':(cfg['hidden_size'],cfg['intermediate_size'])}
    results=[]
    for method in ['lora','delta']:
        initial=snap(method,0,'initial')
        for step in STEPS:
            after=snap(method,step,'after')
            for layer in [0,17,35]:
                for projection,shape in shapes.items():
                    name=f'model.layers.{layer}.{projection}'
                    if method=='lora':
                        b,a=factors(initial,after,name)
                        _, rb=np.linalg.qr(b.numpy(),mode='reduced')
                        _, ra=np.linalg.qr(a.numpy().T,mode='reduced')
                        s=np.linalg.svd(rb@ra.T,compute_uv=False)
                        energy=float(np.sum(s*s)); residual=0.
                    else:
                        idx=after[name+'.idx'].numpy()
                        assert np.array_equal(idx,initial[name+'.idx'].numpy())
                        v=(after[name+'.v'].double()-initial[name+'.v'].double()).numpy()
                        matrix=csr_matrix((v,(idx//shape[1],idx%shape[1])),shape=shape)
                        energy=float(np.sum(v*v))
                        u,s,vt=svds(matrix,k=64,which='LM',tol=1e-7,rng=42)
                        order=np.argsort(s)[::-1];s=s[order];u=u[:,order];vt=vt[order]
                        residual=float(np.linalg.norm(matrix@vt[0]-s[0]*u[:,0])/max(s[0],1e-30))
                        assert residual<1e-5,residual
                    assert energy>0
                    results.append(dict(method=method,step=step,layer=layer,projection=projection,
                        frobenius_norm=energy**.5,stable_rank=energy/s[0]**2,
                        singular_values=s.tolist(),cumulative_energy=(np.cumsum(s*s)/energy).tolist(),
                        top64_tail_energy=max(0.,1-float(np.sum(s*s)/energy)),
                        leading_svd_relative_residual=residual))
    write(OUT/'spectra.json',results)


def aggregate():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],
                         'pdf.fonttype':42,'font.size':10})
    plan=json.loads((OUT/'probe_plan.json').read_text())
    methods=plan.get('methods',['lora','delta']);nmethods=len(methods)
    colors={m:{'lora':'#DD8452','delta':'#4C72B0','full':'#55A868'}[m] for m in methods}
    labels={'lora':'LoRA','delta':'LiT','full':'Full'}
    results=[json.loads(p.read_text()) for p in sorted((OUT/'results').glob('*.json'))]
    assert len(results)==len(STEPS)*nmethods**2 and all(r.get('complete') for r in results)
    records=[];curv=[];boot=np.random.default_rng(42).integers(0,256,(2000,256))
    for result in results:
        job=result['job'];rows={r['multiplier']:r for r in result['measurements']};rho=result['rho0']
        for task in TASKS:
            arrays={m:np.array([[x['nll_sum'],x['tokens']] for x in r['examples'] if x['task']==task]) for m,r in rows.items()}
            baseline=arrays[0.];counts=baseline[:,1]
            assert all(np.array_equal(a[:,1],counts) for a in arrays.values())
            for m,a in arrays.items():
                diffs=a[:,0]-baseline[:,0]
                boots=diffs[boot].sum(1)/counts[boot].sum(1)
                low,high=np.quantile(boots,[.025,.975])
                records.append(dict(**job,task=task,multiplier=m,rho=m*rho,nll=rows[m]['mean_nll'][task],
                    delta_nll=diffs.sum()/counts.sum(),ci_low=low,ci_high=high,applied_norm=rows[m]['applied_norm']))
            for m in [.25,.5,1.]:
                n=rows[-m]['mean_nll'][task];p=rows[m]['mean_nll'][task];z=rows[0.]['mean_nll'][task]
                curv.append(dict(**job,task=task,multiplier=m,radius=m*rho,
                                 slope=(p-n)/(2*m*rho),curvature=(p-2*z+n)/(m*rho)**2))
    csv_write(OUT/'loss_changes.csv',records);csv_write(OUT/'directional_geometry.csv',curv)
    plan=json.loads((OUT/'probe_plan.json').read_text())
    csv_write(OUT/'update_norms.csv',[dict(method=m,step=int(s),actual_step_norm=v,common_radius=plan['rho0'])
              for m,values in plan['norms'].items() for s,v in values.items()])
    # The independently run direction jobs must give the same unperturbed reference loss.
    baseline_audit=[]
    for step in STEPS:
        for ref in colors:
            for task in TASKS:
                pair=[r for r in records if r['step']==step and r['reference']==ref and r['task']==task and r['multiplier']==0.]
                assert len(pair)==nmethods
                error=max(r['nll'] for r in pair)-min(r['nll'] for r in pair)
                assert error<2e-5,(step,ref,task,error)
                baseline_audit.append(dict(step=step,reference=ref,task=task,nll=pair[0]['nll'],duplicate_reference_error=error))
    csv_write(OUT/'reference_losses.csv',baseline_audit)
    figs=OUT/'figures';figs.mkdir(exist_ok=True)
    def save(fig,name):
        for ext in ['pdf','png','svg']:fig.savefig(figs/f'{name}.{ext}',dpi=180,bbox_inches='tight')
        plt.close(fig)
    handles=[Line2D([0],[0],color=colors[m],marker='o',label=labels[m]) for m in colors]
    fig,axes=plt.subplots(nmethods,5,figsize=(17,3.5*nmethods))
    for row,ref in enumerate(colors):
        for col,step in enumerate(STEPS):
            ax=axes[row,col]
            for direction in colors:
                selected={(r['task'],r['multiplier']):r for r in records if r['reference']==ref and r['step']==step and r['direction']==direction}
                ms=[0.,.25,.5,1.]
                x=[-selected['Py150',m]['delta_nll'] for m in ms]
                y=[selected['MeetingBank',m]['delta_nll'] for m in ms]
                ax.plot(x,y,marker='o',ms=4,color=colors[direction])
                for m,xx,yy in zip(ms[1:],x[1:],y[1:]):ax.annotate(str(m),(xx,yy),fontsize=7,xytext=(3,3),textcoords='offset points')
            ax.axhline(0,color='gray',lw=.6);ax.axvline(0,color='gray',lw=.6);ax.grid(alpha=.15)
            ax.set_title(f'Step {step}');ax.spines[['top','right']].set_visible(False)
            if col==0:ax.set_ylabel(f'{labels[ref]} reference\nMeetingBank NLL increase')
            if row==nmethods-1:ax.set_xlabel('Py150 NLL improvement')
    fig.legend(handles=handles,loc='upper center',ncol=nmethods,frameon=False)
    fig.tight_layout(rect=(0,0,1,.93));save(fig,'equal_norm_direction_interference')
    for task in TASKS:
        fig,axes=plt.subplots(nmethods,5,figsize=(17,3.25*nmethods))
        for row,ref in enumerate(colors):
            for col,step in enumerate(STEPS):
                ax=axes[row,col]
                for direction in colors:
                    rr=sorted([r for r in records if r['reference']==ref and r['step']==step and r['direction']==direction and r['task']==task],key=lambda r:r['multiplier'])
                    x=[r['multiplier'] for r in rr];y=[r['delta_nll'] for r in rr]
                    ax.plot(x,y,color=colors[direction],marker='o',ms=3)
                    ax.fill_between(x,[r['ci_low'] for r in rr],[r['ci_high'] for r in rr],color=colors[direction],alpha=.15)
                ax.axhline(0,color='gray',lw=.6);ax.grid(alpha=.15);ax.set_title(f'Step {step}')
                if col==0:ax.set_ylabel(f'{labels[ref]} reference\n{task} NLL change')
                if row==nmethods-1:ax.set_xlabel('Signed radius / common radius')
        fig.legend(handles=handles,loc='upper center',ncol=nmethods,frameon=False)
        fig.tight_layout(rect=(0,0,1,.93));save(fig,f'{task}_directional_loss')
    fig,axes=plt.subplots(nmethods,2,figsize=(11,3.5*nmethods))
    for row,ref in enumerate(colors):
        for col,task in enumerate(TASKS):
            ax=axes[row,col]
            for direction in colors:
                for mult,style in [(.25,':'),(.5,'--'),(1.,'-')]:
                    rr=sorted([r for r in curv if r['reference']==ref and r['direction']==direction and r['task']==task and r['multiplier']==mult],key=lambda r:r['step'])
                    ax.plot([r['step'] for r in rr],[r['curvature'] for r in rr],style,color=colors[direction],marker='o',ms=3,label=f'{labels[direction]}, radius {mult}')
            ax.set_title(f'{labels[ref]} reference / {task}');ax.set_xlabel('Py150 optimizer step');ax.set_ylabel('Directional curvature');ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);fig.tight_layout();save(fig,'directional_curvature')
    spectrum=json.loads((OUT/'spectra.json').read_text())
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for row,proj in enumerate(['self_attn.q_proj','mlp.down_proj']):
        for col,layer in enumerate([0,17,35]):
            ax=axes[row,col]
            for method in colors:
                rr=sorted([r for r in spectrum if r['method']==method and r['layer']==layer and r['projection']==proj],key=lambda r:r['step'])
                ax.plot([r['step'] for r in rr],[r['stable_rank'] for r in rr],color=colors[method],marker='o')
            ax.set_title(f'Layer {layer} / {proj}');ax.set_xlabel('Py150 optimizer step');ax.set_ylabel('Stable rank');ax.grid(alpha=.2)
    fig.legend(handles=handles,loc='upper center',ncol=nmethods,frameon=False);fig.tight_layout(rect=(0,0,1,.94));save(fig,'task_increment_stable_rank')
    fig,axes=plt.subplots(2,3,figsize=(13,7))
    for row,proj in enumerate(['self_attn.q_proj','mlp.down_proj']):
        for col,layer in enumerate([0,17,35]):
            ax=axes[row,col]
            for method in colors:
                for step,style in [(1,':'),(100,'--'),(195,'-')]:
                    r=next(r for r in spectrum if r['method']==method and r['step']==step and r['layer']==layer and r['projection']==proj)
                    energy=np.array(r['cumulative_energy']);x=np.arange(1,65)
                    ax.plot(x,np.pad(energy,(0,64-len(energy)),constant_values=energy[-1]),style,color=colors[method],label=f'{labels[method]}, step {step}')
            ax.set_title(f'Layer {layer} / {proj}');ax.set_xlabel('Leading singular values');ax.set_ylabel('Cumulative energy fraction');ax.set_ylim(0,1.03);ax.grid(alpha=.2)
    axes[0,0].legend(fontsize=7);fig.tight_layout();save(fig,'task_increment_singular_energy')
    write(OUT/'complete.json',dict(jobs=len(results),validation_examples_per_task=256,figures=str(figs),
          interpretation='Local FP32 effective-weight interventions; not full-Hessian flatness or a claim that swapped directions are feasible optimizer steps in the receiving parameterization.'))


if __name__=='__main__':
    import sys
    spectra() if sys.argv[1]=='spectra' else aggregate()

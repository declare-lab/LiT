"""CPU exact singular spectra of selected LiT update matrices, without changing jobs."""
import csv,hashlib,json,math,time
from pathlib import Path
import numpy as np
import torch
from scipy.linalg import svdvals
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import structural_rank
from safetensors import safe_open

ROOT=Path(__file__).resolve().parents[2]
SOURCE=ROOT/'runs/trace-8b-delta-independent-r1match-lr2e-4-seed42-20261119-round0/canonical_delta.pt'
BASE=ROOT/'model/Qwen3-8B-Base'
OUT=ROOT/'runs/trace-8b-independent-merge-lr2e-4-20261119/svd-cstance-lit'

def write(name,obj):
    p=OUT/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)

def analyze(name,state,kind):
    started=time.monotonic();shape=tuple(state['shape']);idx=state['indices'].numpy()
    values=state['values'].double().numpy()
    if kind=='effective_bf16':
        values=((state['base_values'].float()+state['values']).bfloat16().float()-state['base_values'].float()).double().numpy()
    nz=values!=0;ri=idx[nz]//shape[1];ci=idx[nz]%shape[1];vals=values[nz]
    sparse=csr_matrix((vals,(ri,ci)),shape=shape)
    active_r=np.unique(ri);active_c=np.unique(ci)
    # Removing identically zero rows/columns preserves every nonzero singular
    # value. Append the omitted exact zeros to recover the full spectrum.
    dense=sparse[active_r][:,active_c].toarray()
    s=svdvals(dense,check_finite=True,overwrite_a=True)
    s=np.pad(s,(0,min(shape)-len(s)));energy=np.cumsum(s*s)/(s@s)
    frob2=float(vals@vals);assert np.isclose(s@s,frob2,rtol=1e-10,atol=1e-14)
    tol=max(shape)*np.finfo(np.float64).eps*s[0]
    probabilities=s[s>0]/s.sum()
    record=dict(matrix=name,kind=kind,shape=list(shape),selected_parameters=len(idx),nonzero_updates=int(nz.sum()),
        density_percent=100*len(idx)/math.prod(shape),active_rows=len(active_r),active_columns=len(active_c),
        structural_rank=int(structural_rank(sparse)),numerical_rank=int((s>tol).sum()),rank_tolerance=float(tol),
        singular_value_1=float(s[0]),frobenius_norm=math.sqrt(frob2),stable_rank=frob2/float(s[0]**2),
        entropy_effective_rank=float(np.exp(-(probabilities*np.log(probabilities)).sum())),
        energy_participation_rank=float((s@s)**2/np.sum(s**4)),
        energy_percent={str(k):float(100*energy[min(k,len(s))-1]) for k in [1,4,8,16,32,64,128,256,512,1024]},
        ranks_for_energy={str(q):int(np.searchsorted(energy,q/100)+1) for q in [50,90,95,99]},
        elapsed_seconds=time.monotonic()-started)
    index=json.loads((BASE/'model.safetensors.index.json').read_text())['weight_map']
    with safe_open(BASE/index[name],framework='pt') as f:w=f.get_tensor(name)
    assert torch.equal(w.flatten()[state['indices']],state['base_values'])
    base_norm=float(torch.linalg.vector_norm(w.double()))
    record.update(base_frobenius_norm=base_norm,relative_update_frobenius_norm=math.sqrt(frob2)/base_norm)
    return record,s

def main():
    OUT.mkdir(exist_ok=True);torch.set_num_threads(4)
    state=torch.load(SOURCE,map_location='cpu',weights_only=True)
    inventory=[]
    for name,s in state.items():
        v=s['values'].double();effective=(s['base_values'].float()+s['values']).bfloat16().float()-s['base_values'].float()
        inventory.append(dict(matrix=name,shape=list(s['shape']),selected=len(v),raw_nonzero=int(torch.count_nonzero(v)),
            effective_nonzero=int(torch.count_nonzero(effective)),raw_frobenius_norm=float(torch.linalg.vector_norm(v)),
            effective_frobenius_norm=float(torch.linalg.vector_norm(effective.double()))))
    write('matrix_inventory.json',inventory)
    cases=[(f'model.layers.{k}.self_attn.q_proj.weight','raw') for k in [0,18,35]]
    cases.append(('model.layers.18.self_attn.q_proj.weight','effective_bf16'))
    records=[];spectra={}
    for name,kind in cases:
        print('SVD start',name,kind,flush=True)
        write('status.json',dict(phase='svd',matrix=name,kind=kind,completed=len(records),total=len(cases)))
        r,s=analyze(name,state[name],kind);records.append(r);spectra[f'{name}/{kind}']=s
        write('results.json',records)
        print(json.dumps(r),flush=True)
    np.savez(OUT/'singular_values.npz',**spectra)
    with (OUT/'singular_values.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['matrix','kind','index','singular_value','cumulative_energy_percent'])
        for key,s in spectra.items():
            name,kind=key.split('/');energy=np.cumsum(s*s)/(s@s)*100
            for i,(sigma,e) in enumerate(zip(s,energy),1):w.writerow([name,kind,i,sigma,e])
    import matplotlib;matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Serif','font.size':11,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    fig,axes=plt.subplots(1,2,figsize=(10.5,3.7),layout='constrained')
    colors=['#4C72B0','#55A868','#DD8452','#55A868']
    for r,color in zip(records,colors):
        s=spectra[f"{r['matrix']}/{r['kind']}"];k=int(r['matrix'].split('.')[2]);style='--' if r['kind']=='effective_bf16' else '-'
        label=f'Layer {k}'+(' (BF16 effective)' if style=='--' else '')
        nz=s>r['rank_tolerance'];axes[0].semilogy(np.arange(1,len(s)+1)[nz],s[nz],style,color=color,lw=1.7,label=label)
        axes[1].plot(np.arange(1,len(s)+1),100*np.cumsum(s*s)/(s@s),style,color=color,lw=1.7,label=label)
    axes[0].set(xlabel='Singular-value index',ylabel='Singular value',title='LiT update singular spectrum')
    axes[1].set(xlabel='Retained rank',ylabel='Cumulative squared energy (%)',title='Best rank-r approximation',ylim=(0,101))
    axes[1].axhline(90,color='0.65',ls=':',lw=1);axes[1].legend(frameon=False,fontsize=9,loc='lower right')
    for ax in axes:ax.grid(alpha=.15)
    fig.suptitle('Qwen3-8B · C-STANCE · q_proj updates',fontsize=14)
    fig.savefig(OUT/'lit_svd.pdf');fig.savefig(OUT/'lit_svd.png',dpi=180);plt.close(fig)
    middle=records[1];effective=records[3]
    lines=['# LiT SVD: Qwen3-8B / independently trained C-STANCE','',
        'Source: '+str(SOURCE),'',
        'Exact CPU float64 SVD of update matrices, not the full W0 + delta weights. Layer numbers are zero-based. Three q_proj layers were chosen in advance (0, 18, 35); these do not establish the spectrum of all projections. Identically zero rows/columns are removed for computation, with singular-value zeros restored afterward. Energy is sum(sigma^2), and entropy effective rank uses p = sigma / sum(sigma).',
        '', '| Layer / update | Nonzeros | Numerical rank | Stable rank | Entropy effective rank | Rank-1 energy % | Rank-16 energy % | Rank-64 energy % | r90 | r95 | r99 |',
        '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in records:
        lines.append(f"| {r['matrix'].split('.')[2]} / {r['kind']} | {r['nonzero_updates']} | {r['numerical_rank']} | {r['stable_rank']:.2f} | {r['entropy_effective_rank']:.2f} | {r['energy_percent']['1']:.3f} | {r['energy_percent']['16']:.3f} | {r['energy_percent']['64']:.3f} | {r['ranks_for_energy']['90']} | {r['ranks_for_energy']['95']} | {r['ranks_for_energy']['99']} |")
    lines+=['','SVD ranks describe matrix structure, not downstream utility or interference. Frobenius energy is not task performance. Raw sparse degrees of freedom and dense matrix rank are different quantities. BF16-effective update is bf16(W0+delta)-W0 and may differ from the saved raw increment.','']
    (OUT/'report.md').write_text('\n'.join(lines))
    write('complete.json',dict(source_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),matrices=len(state),exact_svd_cases=len(records),device='cpu',svd_dtype='float64',gpu_used=False))
    write('status.json',dict(phase='completed'))

if __name__=='__main__':main()

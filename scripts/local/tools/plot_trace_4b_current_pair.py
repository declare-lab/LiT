"""Publication figures for the current 4B sequential LoRA/LiT pair."""
import csv
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

ROOT=Path(__file__).resolve().parents[3]
PIPE=ROOT/'runs/trace-4b-9b-seven-lr-pipeline-20261121'
OUT=ROOT/'runs/trace-4b-lora5e-5-lit5e-4-matrix-figures-20261123'
TASKS=['C-STANCE','FOMC','MeetingBank','Py150','ScienceQA','NumGLUE-cm','NumGLUE-ds','20Minuten']
COLORS={'LoRA':'#DD8452','LiT':'#4C72B0'}

def write_csv(path,rows):
    with path.open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def main():
    OUT.mkdir(exist_ok=True)
    matrices={};sources=[];curves=[]
    for method,label,lr in [('lora','LoRA','5e-5'),('delta','LiT','5e-4')]:
        choice=json.loads((PIPE/'candidates/4b/sequential'/method/lr/'complete.json').read_text())
        source=Path(choice['sequence'])/'eval/scores.json';d=json.loads(source.read_text())
        a=np.array([[d['R'][str(k)][t] for t in TASKS] for k in range(8)],dtype=float)
        assert a.shape==(8,8) and np.isfinite(a).all()
        assert abs(a[-1].mean()-d['OP'])<1e-8
        assert abs(sum(a[-1,j]-a[j,j] for j in range(7))/8-d['BWT'])<1e-8
        matrices[label]=a
        sources.append(dict(method=label,lr=lr,file=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),OP=d['OP'],BWT=d['BWT']))
        write_csv(OUT/f'{label}_learned_task_matrix.csv',[dict(completed_tasks=k+1,trained_through=TASKS[k],
                  **{t:float(a[k,j]) if j<=k else '' for j,t in enumerate(TASKS)}) for k in range(8)])
        for j,t in enumerate(TASKS):
            for k in range(j,8):
                curves.append(dict(method=label,lr=lr,task=t,completed_tasks=k+1,trained_through=TASKS[k],
                    score=float(a[k,j]),score_after_learning=float(a[j,j]),score_drop=float(a[j,j]-a[k,j])))
    write_csv(OUT/'forgetting_curve_data.csv',curves)
    plt.rcParams.update({'font.family':'serif','font.serif':['DejaVu Serif'],'font.size':11,
                         'axes.titlesize':13,'axes.labelsize':11,'axes.linewidth':.8,
                         'pdf.fonttype':42,'ps.fonttype':42,'mathtext.fontset':'dejavuserif'})
    figures=[]
    fig,axes=plt.subplots(2,4,figsize=(14.8,7.1))
    for j,ax in enumerate(axes.flat):
        if j==7:
            ax.axis('off')
            handles=[Line2D([0],[0],color=COLORS[m],lw=2.1,marker='o',markersize=4,label=m) for m in COLORS]
            ax.legend(handles=handles,loc='upper left',frameon=False,fontsize=13,borderaxespad=0)
            ax.text(0,.70,'Positive drop = forgetting\nNegative drop = improvement',transform=ax.transAxes,fontsize=10.5,va='top',linespacing=1.5)
            ax.text(0,.48,'Task order',transform=ax.transAxes,fontweight='bold',fontsize=11,va='top')
            ax.text(0,.38,'1  C-STANCE     2  FOMC\n3  MeetingBank  4  Py150\n5  ScienceQA    6  NumGLUE-cm\n7  NumGLUE-ds   8  20Minuten',
                    transform=ax.transAxes,fontsize=9.5,va='top',linespacing=1.65)
            continue
        values=[]
        for label,a in matrices.items():
            x=np.arange(j+1,9);y=a[j,j]-a[j:,j];values.extend(y)
            ax.plot(x,y,color=COLORS[label],lw=2.1,marker='o',ms=4,mew=0,zorder=3)
        lo,hi=min(values),max(values);pad=max(1.2,(hi-lo)*.12)
        ax.set_ylim(min(-1.2,lo-pad),max(2.,hi+pad));ax.set_xlim(.7,8.3)
        ax.axhline(0,color='#909090',lw=.8,ls='--',zorder=1)
        ax.grid(axis='y',color='#e7e7e7',lw=.7,zorder=0)
        ax.set_xticks(range(1,9));ax.yaxis.set_major_locator(MaxNLocator(nbins=5))
        ax.set_title(TASKS[j],fontweight='bold',pad=10)
        ax.spines[['top','right']].set_visible(False)
        if j%4==0:ax.set_ylabel('Score drop from task completion')
        if j>=4:ax.set_xlabel('Tasks completed')
    fig.suptitle('Qwen3-4B',fontweight='bold',fontsize=20,y=.99)
    fig.subplots_adjust(left=.065,right=.985,bottom=.11,top=.88,wspace=.29,hspace=.38)
    fig.text(.065,.023,'Drop = score immediately after learning a task − score after a later task.  20Minuten has no subsequent task.',fontsize=10,color='#555555')
    figures.append(('trace_4b_forgetting_curves',fig))

    fig,axes=plt.subplots(1,2,figsize=(15.6,8.0))
    mask=np.triu(np.ones((8,8),dtype=bool),k=1)
    for ax,(label,a) in zip(axes,matrices.items(),strict=True):
        cmap=LinearSegmentedColormap.from_list(label,['#fffdfb',COLORS[label]])
        cmap.set_bad('#f2f2f2')
        im=ax.imshow(np.ma.array(a,mask=mask),vmin=0,vmax=100,cmap=cmap,aspect='equal')
        for k in range(8):
            for j in range(k+1):
                ax.text(j,k,f'{a[k,j]:.1f}',ha='center',va='center',fontsize=10.5,
                        fontweight='bold' if k==j else 'normal',color='white' if label=='LiT' and a[k,j]>=70 else '#202020')
        ax.set_xticks(range(8),TASKS,rotation=40,ha='right',rotation_mode='anchor')
        ax.set_yticks(range(8),TASKS)
        ax.set_xticks(np.arange(-.5,8,1),minor=True);ax.set_yticks(np.arange(-.5,8,1),minor=True)
        ax.grid(which='minor',color='white',lw=1.5);ax.tick_params(which='minor',bottom=False,left=False)
        ax.tick_params(which='major',length=0,pad=6)
        for spine in ax.spines.values():spine.set_visible(False)
        ax.set_title(label,color=COLORS[label],fontweight='bold',fontsize=18,pad=14)
        ax.set_xlabel('Evaluated task',labelpad=12)
        if label=='LoRA':ax.set_ylabel('After training task',labelpad=12)
        cb=fig.colorbar(im,ax=ax,orientation='horizontal',fraction=.035,pad=.29,aspect=35)
        cb.set_label('Task score',labelpad=3);cb.set_ticks([0,20,40,60,80,100]);cb.outline.set_visible(False)
    fig.suptitle('Qwen3-4B',fontweight='bold',fontsize=20,y=.985)
    fig.subplots_adjust(left=.095,right=.985,bottom=.08,top=.88,wspace=.36)
    fig.text(.5,.018,'Rows follow training order. Tasks not yet learned are masked; bold cells mark initial task performance.',ha='center',fontsize=10,color='#555555')
    figures.append(('trace_4b_performance_matrix',fig))

    outputs=[]
    with PdfPages(OUT/'trace_4b_performance_and_forgetting.pdf') as pdf:
        for name,fig in figures:
            pdf.savefig(fig)
            for ext in ['pdf','png','svg']:
                f=OUT/f'{name}.{ext}';fig.savefig(f,dpi=220,facecolor='white');outputs.append(str(f))
            plt.close(fig)
    outputs.append(str(OUT/'trace_4b_performance_and_forgetting.pdf'))
    (OUT/'sources.json').write_text(json.dumps(dict(sources=sources,outputs=outputs,colors=COLORS,
        heatmap='Lower triangle only; same 0-100 range for both methods; diagonal bold.',
        forgetting='R[j,j] - R[k,j], k >= j. Positive is score loss; negative is improvement. Per-task y ranges.',
        excluded_curve='20Minuten is last and has no post-learning observation.',learning_rates_shown_in_figures=False),indent=2)+'\n')
    print('\n'.join(outputs))

if __name__=='__main__':main()

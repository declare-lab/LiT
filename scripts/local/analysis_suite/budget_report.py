"""Keep all requested budget settings visible, including failed extrapolations."""
import csv
from pathlib import Path
from scripts.local.analysis_suite.prepare import OUT
from scripts.local.trace_pipeline.common import read,write

def main():
    rows=[];matrix=[]
    for j in read(OUT/'plan.json')['trace_budgets']:
        folder=OUT/'training'/j['name'];result=folder/'complete.json'
        row=dict(method='LiT' if j['method']=='delta' else 'Full',requested_percent=j['requested_percent'],actual_percent=j['actual_percent'],parameters=j['trainable_parameters'],lr=j['lr'],status='queued',OP=None,BWT=None,conventional_BWT=None)
        if result.exists():
            r=read(result);row.update(status='completed',**{k:r[k] for k in ['OP','BWT','conventional_BWT']})
            for k,scores in enumerate(r['matrix']):
                for task,score in scores.items():matrix.append(dict(method=row['method'],percent=row['requested_percent'],completed_task=j['tasks'][k],evaluated_task=task,score=score))
        elif (folder/'evaluation_failed.json').exists() or (OUT/'smoke'/j['name']/'evaluation_failed.json').exists():row['status']='failed_see_logs'
        elif (folder/'process.json').exists():row['status']='running_or_interrupted'
        rows.append(row)
    write(OUT/'budget_results.json',dict(rows=rows,matrix=matrix,lr_policy=read(OUT/'plan.json')['scaling']))
    for name,records in [('budget_results',rows),('budget_performance_matrices',matrix)]:
        if not records:continue
        with (OUT/f'{name}.csv').open('w') as f:
            w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    complete=[r for r in rows if r['status']=='completed']
    if not complete:return
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'pdf.fonttype':42,'font.family':'serif'})
    fig,axes=plt.subplots(1,2,figsize=(10,4))
    for ax,metric in zip(axes,['OP','BWT']):
        lit=[r for r in complete if r['method']=='LiT']
        if lit:ax.plot([r['actual_percent'] for r in lit],[r[metric] for r in lit],'o-',color='#4C72B0',label='LiT')
        for r in complete:
            if r['method']=='Full':ax.scatter([100],[r[metric]],color='#55A868',marker='s',label='Full')
        ax.set(xlabel='Trainable parameters / Full (%)',ylabel=metric,xscale='log');ax.grid(alpha=.2);ax.legend()
    fig.tight_layout();fig.savefig(OUT/'trace_budget_performance.pdf',bbox_inches='tight');plt.close(fig)
if __name__=='__main__':main()

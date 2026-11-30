"""Export selected TRACE matrices and learned-task forgetting data without rescoring."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile

ROOT = Path(__file__).resolve().parents[3]
PIPE = ROOT / 'runs/trace-4b-9b-seven-lr-pipeline-20261121'
BACKFILL = ROOT / 'runs/trace-8b-full-performance-matrix-20261123'
OUT = ROOT / 'runs/trace-selected-performance-matrices-20261123'
TASKS = ['C-STANCE','FOMC','MeetingBank','Py150','ScienceQA','NumGLUE-cm','NumGLUE-ds','20Minuten']

def read(path):
    return json.loads(path.read_text())

def csv_write(path, records):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(records[0]))
        writer.writeheader(); writer.writerows(records)

def main():
    OUT.mkdir(exist_ok=True)
    summary, long, curves, sources = [], [], [], []
    all_matrices = {}
    for key, model in [('4b','Qwen3-4B-Base'),('8b','Qwen3-8B-Base'),('9b','Qwen3.5-9B-Base')]:
        for method in ['lora','delta']:
            label = 'LoRA' if method == 'lora' else 'LiT'
            if key == '8b':
                lr = '5e-4' if method == 'lora' else '1e-3'
                seq = ROOT / f'runs/trace-8b-{method}-persistent-alpha2-sweep-lr{lr}-seed42-20261120'
                selection = 'historical_test_OP'
            else:
                selected = read(PIPE / 'selection' / f'{key}-{method}-sequential.json')['selected']
                seq, lr = Path(selected['sequence']), selected['lr']
                selection = 'clean_validation_mean_excluding_FOMC'
            source = seq / 'eval/scores.json'; original = read(source)
            R = {str(k): dict(original['R'][str(k)]) for k in range(8)}
            source_paths = [source]
            if key == '8b':
                extra = BACKFILL / method / 'matrix.json'
                if extra.exists():
                    supplement = read(extra)['R']
                    for k in range(8):
                        for task, value in R[str(k)].items():
                            assert supplement[str(k)][task] == value
                    R = supplement; source_paths.append(extra)
            op = sum(R['7'][t] for t in TASKS) / 8
            bwt = sum(R['7'][t] - R[str(j)][t] for j,t in enumerate(TASKS[:-1])) / 8
            expected_op = original['OP']['7'] if isinstance(original['OP'],dict) else original['OP']
            expected_bwt = original['BWT']['7'] if isinstance(original['BWT'],dict) else original['BWT']
            assert abs(op-expected_op)<1e-4 and abs(bwt-expected_bwt)<1e-4
            summary.append(dict(model=model,method=label,lr=lr,selection=selection,OP=op,BWT=bwt,
                                **R['7'],matrix_cells=sum(len(r) for r in R.values())))
            wide=[]
            for k in range(8):
                wide.append(dict(completed_tasks=k+1,trained_through=TASKS[k],**{t:R[str(k)].get(t,'') for t in TASKS}))
                for j,t in enumerate(TASKS):
                    value=R[str(k)].get(t)
                    if value is not None:
                        long.append(dict(model=model,method=label,lr=lr,completed_tasks=k+1,
                                         trained_through=TASKS[k],evaluated_task=t,learned=j<=k,score=value))
                    if j<=k:
                        assert value is not None
                        diagonal=R[str(j)][t]
                        best=max(R[str(s)][t] for s in range(j,k+1))
                        curves.append(dict(model=model,method=label,lr=lr,completed_tasks=k+1,
                                           trained_through=TASKS[k],evaluated_task=t,score=value,
                                           diagonal_score=diagonal,drop_from_diagonal=diagonal-value,
                                           drop_from_best_so_far=best-value))
            csv_write(OUT/f'{key}_{label}_lr{lr}_matrix.csv',wide)
            all_matrices[(key,label)]=(R,lr)
            sources.append(dict(model=model,method=label,lr=lr,selection=selection,files=[dict(
                path=str(f),sha256=hashlib.sha256(f.read_bytes()).hexdigest()) for f in source_paths]))
    csv_write(OUT/'selected_summary.csv',summary)
    csv_write(OUT/'performance_matrix_long.csv',long)
    csv_write(OUT/'forgetting_curves.csv',curves)
    (OUT/'sources.json').write_text(json.dumps(sources,indent=2)+'\n')
    (OUT/'README.txt').write_text(
        'Rows: checkpoint after training each task. Columns: evaluated official test task.\n'
        'Scores retain their task metrics on a 0-100 scale; not all are accuracy.\n'
        'Empty cells mean not evaluated, never zero. 8B upper-triangle cells are supplementary evaluations.\n'
        '4B/9B learning rates selected on clean validation excluding FOMC. Historical 8B selected on test OP.\n'
        'OP = mean of final eight scores. BWT = sum(final - diagonal for first seven tasks)/8.\n'
        'drop_from_diagonal = diagonal - current (positive means forgetting; negative means improvement).\n'
        'drop_from_best_so_far = max score since learning task - current.\n'
        'Supplementary unseen-task evaluations do not change learned-task curves, final OP or BWT.\n')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    colors={'LoRA':'#DD8452','LiT':'#4C72B0'}
    fig, axes=plt.subplots(3,8,figsize=(22,9),sharex=True,sharey=True)
    for row,key in enumerate(['4b','8b','9b']):
        for j,task in enumerate(TASKS):
            ax=axes[row,j]
            for label in ['LoRA','LiT']:
                R,lr=all_matrices[(key,label)]
                ax.plot(range(j+1,9),[R[str(j)][task]-R[str(k)][task] for k in range(j,8)],
                        color=colors[label],marker='o',markersize=3,label=f'{label} ({lr})')
            ax.axhline(0,color='gray',lw=.6); ax.grid(alpha=.2)
            ax.set_title(task,fontsize=10); ax.set_xticks(range(1,9))
            if j==0: ax.set_ylabel(f'{key.upper()}\nScore drop from initial learning')
            if row==2: ax.set_xlabel('Tasks completed')
            if j==7: ax.legend(fontsize=8,loc='upper left')
    fig.suptitle('Learned-task forgetting | positive = score loss | LoRA orange, LiT blue',fontsize=15)
    fig.tight_layout(rect=(0,0,1,.96))
    for suffix in ['png','pdf']: fig.savefig(OUT/f'forgetting_curves.{suffix}',dpi=180)
    plt.close(fig)
    with zipfile.ZipFile(OUT/'trace_matrices_and_curves.zip','w',zipfile.ZIP_DEFLATED) as archive:
        for f in sorted(OUT.iterdir()):
            if f.is_file() and f.suffix!='.zip':archive.write(f,f.name)
    print(json.dumps(summary,ensure_ascii=False,indent=2))

if __name__=='__main__': main()

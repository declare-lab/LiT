"""Plot current TRACE comparisons together, using recorded learned-task scores only."""
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np

from plot_trace_4b_current_pair import ROOT, PIPE, TASKS, COLORS, write_csv

OUT = ROOT / 'runs/trace-4b-8b-9b-current-forgetting-figures-20261123'
MODELS = [('4b', 'Qwen3-4B'), ('8b', 'Qwen3-8B'), ('9b', 'Qwen3.5-9B')]
RATES = {'4b': {'LoRA': '5e-5', 'LiT': '5e-4'},
         '8b': {'LoRA': '5e-4', 'LiT': '1e-3'},
         '9b': {'LoRA': '2e-4', 'LiT': '1e-3'}}


def load_data():
    matrices, sources, curves, summary = {}, [], [], []
    for key, model in MODELS:
        for method, label in [('lora', 'LoRA'), ('delta', 'LiT')]:
            lr = RATES[key][label]
            if key == '8b':
                seq = ROOT / f'runs/trace-8b-{method}-persistent-alpha2-sweep-lr{lr}-seed42-20261120'
                selection = 'historical_test_OP'
            else:
                candidate = PIPE / 'candidates' / key / 'sequential' / method / lr / 'complete.json'
                seq = Path(json.loads(candidate.read_text())['sequence'])
                selection = 'user_requested_5e-4' if key == '4b' and label == 'LiT' else 'clean_validation_mean_excluding_FOMC'
            source = seq / 'eval/scores.json'
            d = json.loads(source.read_text())
            a = np.full((8, 8), np.nan)
            for k in range(8):
                for j in range(k + 1):
                    a[k, j] = d['R'][str(k)][TASKS[j]]
            assert np.isfinite(a[np.tril_indices(8)]).all()
            op = a[-1].mean()
            bwt = sum(a[-1, j] - a[j, j] for j in range(7)) / 8
            for metric, actual in [('OP', op), ('BWT', bwt)]:
                expected = d[metric]['7'] if isinstance(d[metric], dict) else d[metric]
                assert abs(actual - expected) < 1e-4, (key, label, metric)
            matrices[key, label] = a
            summary.append(dict(model=model, method=label, lr=lr, OP=op, BWT=bwt))
            sources.append(dict(model=model, method=label, lr=lr, selection=selection,
                                path=str(source), sha256=hashlib.sha256(source.read_bytes()).hexdigest()))
            write_csv(OUT / f'{key}_{label}_learned_task_matrix.csv', [dict(
                completed_tasks=k + 1, trained_through=TASKS[k],
                **{t: float(a[k, j]) if j <= k else '' for j, t in enumerate(TASKS)}) for k in range(8)])
            for j, task in enumerate(TASKS):
                for k in range(j, 8):
                    curves.append(dict(model=model, method=label, lr=lr, task=task,
                                       completed_tasks=k + 1, score=float(a[k, j]),
                                       score_after_learning=float(a[j, j]),
                                       score_drop=float(a[j, j] - a[k, j])))
    write_csv(OUT / 'forgetting_curve_data.csv', curves)
    write_csv(OUT / 'summary.csv', summary)
    return matrices, sources


def save(fig, name):
    for ext in ['pdf', 'png', 'svg']:
        path = OUT / f'{name}.{ext}'
        fig.savefig(path, dpi=180, facecolor='white')
        print(path)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    matrices, sources = load_data()
    plt.rcParams.update({'font.family': 'serif', 'font.serif': ['DejaVu Serif'],
                         'font.size': 11, 'axes.linewidth': .8,
                         'pdf.fonttype': 42, 'ps.fonttype': 42})
    # One row per model; the same task uses the same y range across all models.
    fig, axes = plt.subplots(3, 7, figsize=(21, 9.5), sharex=True, sharey='col')
    for j, task in enumerate(TASKS[:-1]):
        values = []
        for row, (key, model) in enumerate(MODELS):
            ax = axes[row, j]
            for label in COLORS:
                a = matrices[key, label]
                y = a[j, j] - a[j:, j]
                values.extend(y)
                ax.plot(range(j + 1, 9), y, color=COLORS[label], marker='o',
                        ms=3.4, lw=1.9, zorder=3)
            ax.axhline(0, color='#999999', ls='--', lw=.7)
            ax.grid(axis='y', color='#e7e7e7', lw=.7)
            ax.spines[['top', 'right']].set_visible(False)
            ax.set_xlim(.7, 8.3)
            ax.set_xticks(range(1, 9))
            ax.tick_params(labelsize=9)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=4))
            if row == 0:
                ax.set_title(task, fontweight='bold', fontsize=12, pad=12)
            if j == 0:
                ax.set_ylabel(model, fontweight='bold', fontsize=14, labelpad=14)
        lo, hi = min(values), max(values)
        pad = max(.6, (hi - lo) * .10)
        axes[0, j].set_ylim(lo - pad, hi + pad)
    handles = [Line2D([0], [0], color=COLORS[m], lw=2.2, marker='o', ms=4, label=m) for m in COLORS]
    fig.legend(handles=handles, loc='upper center', bbox_to_anchor=(.52, .995),
               ncol=2, frameon=False, fontsize=15)
    fig.subplots_adjust(left=.075, right=.99, top=.90, bottom=.045, wspace=.28, hspace=.28)
    fig.text(.012, .53, 'Score drop from task completion (points)', rotation=90,
             ha='center', va='center', fontsize=13)
    save(fig, 'trace_4b_8b_9b_forgetting_curves')

    # One single-page figure containing all six learned-task matrices.
    fig, axes = plt.subplots(3, 2, figsize=(15, 19))
    images = {}
    for row, (key, model) in enumerate(MODELS):
        for col, label in enumerate(COLORS):
            ax = axes[row, col]
            a = matrices[key, label]
            cmap = LinearSegmentedColormap.from_list(label, ['#fffdfb', COLORS[label]])
            cmap.set_bad('#f2f2f2')
            images[label] = ax.imshow(np.ma.masked_invalid(a), vmin=0, vmax=100, cmap=cmap)
            for k in range(8):
                for j in range(k + 1):
                    ax.text(j, k, f'{a[k, j]:.1f}', ha='center', va='center', fontsize=10,
                            fontweight='bold' if k == j else 'normal',
                            color='white' if label == 'LiT' and a[k, j] >= 70 else '#202020')
            ax.set_yticks(range(8), TASKS, fontsize=10)
            if row == 2:
                ax.set_xticks(range(8), TASKS, rotation=40, ha='right', rotation_mode='anchor', fontsize=10)
                ax.set_xlabel('Evaluated task', labelpad=12)
            else:
                ax.set_xticks(range(8), [str(j) for j in range(1, 9)])
            ax.set_xticks(np.arange(-.5, 8, 1), minor=True)
            ax.set_yticks(np.arange(-.5, 8, 1), minor=True)
            ax.grid(which='minor', color='white', lw=1.3)
            ax.tick_params(which='both', length=0, pad=5)
            for spine in ax.spines.values():
                spine.set_visible(False)
            ax.set_title(f'{model}  |  {label}', fontsize=17, fontweight='bold', color=COLORS[label], pad=12)
            if col == 0:
                ax.set_ylabel('After training task', labelpad=12)
    fig.subplots_adjust(left=.14, right=.98, top=.97, bottom=.17, wspace=.43, hspace=.22)
    for col, label in enumerate(COLORS):
        pos = axes[2, col].get_position()
        cax = fig.add_axes([pos.x0, .065, pos.width, .012])
        cb = fig.colorbar(images[label], cax=cax, orientation='horizontal')
        cb.set_label('Task score'); cb.set_ticks([0, 20, 40, 60, 80, 100]); cb.outline.set_visible(False)
    fig.text(.52, .022, 'Rows follow training order. Gray cells: tasks not yet learned. Bold cells: score immediately after learning.',
             ha='center', fontsize=10, color='#555555')
    save(fig, 'trace_4b_8b_9b_performance_matrix')
    (OUT / 'sources.json').write_text(json.dumps(dict(sources=sources, colors=COLORS,
        forgetting='R[j,j] - R[k,j], k >= j; positive means score loss. Same y limits within each task across models.',
        heatmap='Learned-task lower triangle only; all panels share 0-100 range.',
        note='4B LiT uses requested 5e-4; historical 8B selection used test OP. Learning rates omitted from figures.'), indent=2) + '\n')


if __name__ == '__main__':
    main()

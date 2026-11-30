"""Select on validation only, separately for own models and a single merged model."""
import json
import sys
from pathlib import Path
from scripts.local.trace_independent_sweep.postprocess import own_models, merged_model, score, write


def main():
    sweep = Path(sys.argv[1]); method = sys.argv[2]
    from scripts.local.trace_independent_sweep.extensions import run_pending
    run_pending(sweep, method)
    plan = json.loads((sweep/'plan.json').read_text()); candidates = []
    grid = plan.get('grid_by_method', {}).get(method, plan['grid'])
    for lr in grid:
        p = sweep/'candidates'/f'{method}-{lr}'
        assert (p/'complete.json').exists()
        for row in json.loads((p/'scores.json').read_text())['summary']:
            if row['case'] != 'own' and float(row['case'].removeprefix('all_sum_')) not in plan['merge_scales']:
                continue
            candidates.append(dict(lr=lr, **row))
    def key(r):
        scale = 1. if r['case'] == 'own' else float(r['case'].removeprefix('all_sum_'))
        return (-r['average_score'], r['average_content_nll'], float(r['lr']), abs(scale-1))
    own = min([r for r in candidates if r['case'] == 'own'], key=key)
    merged = min([r for r in candidates if r['case'] != 'own'], key=key)
    selection = dict(method=method, own=own, merged=merged, candidates=candidates,
                     selection_tasks=plan['selection_tasks'], criterion=plan['selection_rule'],
                     boundary_optimum={k: v['lr'] in [grid[0], grid[-1]] for k,v in [('own',own),('merged',merged)]})
    write(sweep/f'{method}.selection.json', selection)
    for kind, choice in [('own', own), ('merged', merged)]:
        job = next(j for j in plan['jobs'] if j['method']==method and j['lr']==choice['lr'])
        out = sweep/'selected_test'/method/kind; out.mkdir(parents=True, exist_ok=True)
        write(out/'selection.json', choice)
        if kind == 'own': own_models(job, out, job['data'], job['tasks'])
        else: merged_model(job, out, job['data'], job['tasks'], float(choice['case'].removeprefix('all_sum_')))
        score(out, job['data'], job['tasks'])
        write(out/'complete.json', dict(split='official_test', method=method, selection=choice))
    from scripts.local.trace_independent_sweep.archive import wait_for_archives
    wait_for_archives(sweep, method)
    write(sweep/f'{method}.complete.json', selection)


if __name__ == '__main__': main()

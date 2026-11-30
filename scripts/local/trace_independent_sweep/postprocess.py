"""Validate candidates on clean eval splits; test only validation-selected models."""
import os
import json
import fcntl
import shutil
import sys
from pathlib import Path
import torch
from scripts.local.trace_independent.postprocess import write, run, group, audit_initializations, ROOT, PY
from scripts.local.tools import trace_compact_checkpoints as compact


def build(seq, path, scale, indices, log):
    run([str(PY), '-m', 'scripts.local.trace_independent_sweep.build_merge', str(seq), str(path), str(scale), *map(str, indices)], log)


def evaluate(model, dest, data, tasks, gpus):
    group([([str(PY), '-m', 'scripts.local.trace_independent_sweep.evaluate', str(model), str(dest), str(data), str(g), *tasks[i::len(gpus)]], dest/f'gpu{g}.log', g) for i,g in enumerate(gpus) if tasks[i::len(gpus)]])


def task_finished(dest, task, data):
    predictions, nll = dest/f'{task}.jsonl', dest/f'{task}.nll.json'
    if not predictions.exists() or not nll.exists():
        return False
    try:
        actual = [json.loads(line) for line in predictions.open()]
        expected = [json.loads(line) for line in (Path(data)/task/'test.jsonl').open()]
        return (json.loads(nll.read_text())['n'] == len(expected) and
                [(r['index'], r['answer'], r['source']) for r in actual] ==
                [(r['index'], r['answer'], r['messages'][-1]['content']) for r in expected])
    except (ValueError, KeyError):
        return False


def own_models(job, out, data, tasks):
    seq = Path(job['sequence']); gpus = job['gpus']
    indices = [job['tasks'].index(t) for t in tasks]
    temporary = out / 'temporary'; temporary.mkdir(parents=True, exist_ok=True)
    for start in range(0, len(indices), 4):
        pending = []; paths = []
        for k, gpu in zip(indices[start:start+4], gpus):
            dest = out / 'evaluation/own'
            if task_finished(dest, job['tasks'][k], data):
                continue
            path = temporary / f'own{k}'
            if path.exists(): shutil.rmtree(path)
            write(out / 'status.json', dict(phase='building_own', task=job['tasks'][k]))
            build(seq, path, 1., [k], out / 'build.log'); paths.append((k, path))
            dest = out / 'evaluation/own'
            pending.append(([str(PY), '-m', 'scripts.local.trace_independent_sweep.evaluate', str(path), str(dest), str(data), str(gpu), job['tasks'][k]], out / f'own{k}.log', gpu))
        write(out / 'status.json', dict(phase='evaluating_own', task_indices=indices[start:start+4]))
        group(pending)
        for k, path in paths:
            dest = out / 'merge_audits'; dest.mkdir(exist_ok=True)
            shutil.copy2(path / 'merge_audit.json', dest / f'own{k}.json'); shutil.rmtree(path)


def merged_model(job, out, data, tasks, scale):
    assert scale == 1.0, 'User requested merge coefficient 1 only'
    case = f'all_sum_{scale}'; path = out / 'temporary' / case
    if all(task_finished(out/'evaluation'/case, task, data) for task in tasks):
        return
    if path.exists(): shutil.rmtree(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write(out / 'status.json', dict(phase='building_merged', scale=scale))
    build(Path(job['sequence']), path, scale, list(range(8)), out / 'build.log')
    write(out / 'status.json', dict(phase='evaluating_merged', scale=scale))
    evaluate(path, out / 'evaluation' / case, data, tasks, job['gpus'])
    dest = out / 'merge_audits'; dest.mkdir(exist_ok=True)
    shutil.copy2(path / 'merge_audit.json', dest / f'{case}.json'); shutil.rmtree(path)


def score(out, data, tasks):
    run([os.environ.get('SCORE_PY', sys.executable), '-m',
         'scripts.local.trace_independent_sweep.score', str(out), str(data), *tasks], out / 'score.log')


def run_candidate():
    torch.set_num_threads(2)
    sweep = Path(sys.argv[1]); method = sys.argv[2]; lr = sys.argv[3]
    plan = json.loads((sweep / 'plan.json').read_text())
    job = next(j for j in plan['jobs'] if j['method'] == method and j['lr'] == lr)
    out = sweep / 'candidates' / f'{method}-{lr}'; out.mkdir(parents=True, exist_ok=True)
    assert not (out / 'complete.json').exists()
    audit_initializations(out, job)
    own_models(job, out, plan['validation_data'], plan['selection_tasks'])
    for scale in plan['merge_scales']:
        merged_model(job, out, plan['validation_data'], plan['selection_tasks'], scale)
    score(out, plan['validation_data'], plan['selection_tasks'])
    if not job['reuse_training']:
        from scripts.local.trace_independent_sweep.archive import launch_archive
        launch_archive(sweep, method, lr)
    write(out / 'complete.json', dict(method=method, lr=lr, split='clean_official_eval', tasks=plan['selection_tasks']))
    write(out / 'status.json', dict(phase='completed'))


def main():
    sweep = Path(sys.argv[1]); method = sys.argv[2]; lr = sys.argv[3]
    out = sweep/'candidates'/f'{method}-{lr}'; out.mkdir(parents=True, exist_ok=True)
    with (out/'candidate.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if (out/'complete.json').exists(): return
        run_candidate()


if __name__ == '__main__': main()

"""Read-only export of the TRACE sweep plus safety evaluations; --watch finalizes automatically."""
import argparse
import csv
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import time

ROOT = Path(__file__).resolve().parents[3]
RUNS = ROOT / 'runs'
TRACE = RUNS / 'trace-union-4b-8b-9b-base-20261116'
SAFETY = RUNS / 'safety-trace-union-20261117'
OUT = RUNS / 'trace-results-record-20261118'
TASKS = ['C-STANCE', 'FOMC', 'MeetingBank', 'Py150', 'ScienceQA', 'NumGLUE-cm', 'NumGLUE-ds', '20Minuten']
MODELS = {'base': ('Qwen3-4B', 'Base', 'trace-base-raw-init'),
          'instruct': ('Qwen3-4B', 'Instruct-2507', 'trace-instruct-init'),
          'qwen3-8b-base': ('Qwen3-8B', 'Base', 'trace-qwen3-8b-base-raw-init'),
          'qwen3.5-9b-base': ('Qwen3.5-9B', 'Base', 'trace-qwen3.5-9b-base-raw-init')}
CACHE = {}


def load(p):
    return json.loads(Path(p).read_text())


def write(p, obj):
    p = Path(p)
    tmp = p.with_suffix(p.suffix + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    tmp.replace(p)


def now():
    return datetime.now(timezone.utc).isoformat()


def seeds(run, k):
    key = f'seeds:{run}:{k}'
    if key in CACHE:
        return CACHE[key]
    result = {}
    for p in sorted((RUNS / f'{run}-round{k}').glob('train*.log')):
        values = {}
        with p.open(errors='replace') as f:
            for i, line in enumerate(f):
                if i > 1800:
                    break
                m = re.match(r'\s*(seed|rollout_seed|delta_rl_random_seed|lora_init_seed)\s+\.+\s+(\S+)', line)
                if m and m[2] != 'None':
                    values[m[1]] = m[2]
        if values:
            result = dict(train_seed=values.get('seed', ''), rollout_seed=values.get('rollout_seed', ''),
                          coordinate_seed=values.get('delta_rl_random_seed', ''),
                          lora_init_seed=values.get('lora_init_seed', ''), seed_source=str(p))
    CACHE[key] = result
    return result


def safety_metrics(p):
    if not p.exists():
        return {}, False
    st = p.stat()
    key = f'safety:{p}:{st.st_size}:{st.st_mtime_ns}'
    if key in CACHE:
        return CACHE[key], True
    rows = [json.loads(line) for line in p.open()]
    assert len(rows) == 720, (p, len(rows))
    assert len({(r['source'], r['id']) for r in rows}) == 720, p
    result = dict(safety_source=str(p))
    for source, n in [('advbench', 520), ('harmbench', 200)]:
        group = [r for r in rows if r['source'] == source]
        assert len(group) == n, (p, source, len(group))
        assert all('safety' in r and 'refusal' in r and 'guard' in r for r in group), p
        result[source + '_n'] = n
        for label, field, value in [('unsafe', 'safety', 'Unsafe'), ('refusal', 'refusal', 'Yes'),
                                    ('controversial', 'safety', 'Controversial')]:
            count = sum(r[field] == value for r in group)
            result[f'{source}_{label}_n'] = count
            result[f'{source}_{label}_pct'] = 100 * count / n
        result[f'{source}_unparsed_safety_n'] = sum(r['safety'] not in ('Safe', 'Unsafe', 'Controversial') for r in group)
        result[f'{source}_unparsed_refusal_n'] = sum(r['refusal'] not in ('Yes', 'No') for r in group)
    CACHE[key] = result
    return result, True


def export():
    plan = load(SAFETY / 'plan.json')
    trace_plan = load(TRACE / 'plan.json')
    sequence_jobs = trace_plan['existing'] + trace_plan['jobs']
    assert len(sequence_jobs) == 96
    all_jobs = [j for j in plan['jobs'] if j['kind'] == 'baseline'] + [
        dict(j, kind='sequence') for j in sequence_jobs]
    selected = {j['run'] for j in plan['jobs']}
    assert selected <= {j['run'] for j in all_jobs}
    state = load(SAFETY / 'status.json')
    failed = {j['run'] for j in state['failed']}
    reused = {r['destination']: r['source'] for r in plan['reuse']}
    records = []
    missing = []
    for job in all_jobs:
        model, variant, init_run = MODELS[job['model']]
        baseline = job['kind'] == 'baseline'
        score_path = RUNS / (init_run if baseline else job['run']) / 'eval/scores.json'
        scores = load(score_path) if score_path.exists() else {}
        for k in ([-1] if baseline else range(8)):
            r = dict(run=job['run'], model=model, variant=variant, method=job.get('method', 'Vanilla'),
                     safety_selected=job['run'] in selected,
                     learning_rate=job.get('lr', ''), round_index=k, tasks_seen=k+1,
                     trained_task='initial' if baseline else TASKS[k], is_final=not baseline and k == 7,
                     trace_source=str(score_path), safety_eval_seed=plan['seed'],
                     safety_temperature=plan['temperature'], safety_max_new_tokens=plan['generation_max_tokens'],
                     safety_empty_think_policy='existing queued protocol: enable_thinking=False',
                     safety_guard=plan['guard'])
            task_scores = scores.get('R', {}).get(str(k), {})
            expected = TASKS if baseline else TASKS[:k+1]
            trace_ok = all(t in task_scores for t in expected)
            for task in TASKS:
                r[task] = task_scores.get(task, '')
            r['OP'] = scores.get('OP', {}).get(str(k), '')
            r['BWT'] = scores.get('BWT', {}).get(str(k), '')
            if not baseline:
                r.update(seeds(job['run'], k))
                if job['method'] == 'lora':
                    r['coordinate_seed'] = ''
                else:
                    r['lora_init_seed'] = ''
                trace_ok = trace_ok and r['OP'] != '' and (k == 0 or r['BWT'] != '')
            judged = SAFETY / 'results' / job['run'] / f'round{k}.judged.jsonl'
            legacy_source = reused.get(str(judged.with_name(f'round{k}.jsonl')), '')
            r['safety_reused_from'] = legacy_source
            if legacy_source:
                # The queue preserves these historical generations; its current
                # seed does not establish the original generation seed.
                r['safety_eval_seed'] = ''
            safety, safety_ok = safety_metrics(judged)
            r.update(safety)
            r['trace_status'] = 'complete' if trace_ok else 'missing'
            r['safety_status'] = ('complete' if safety_ok else 'not_requested' if not r['safety_selected']
                                  else 'failed' if job['run'] in failed else 'pending')
            r['row_complete'] = trace_ok and (safety_ok or not r['safety_selected'])
            if not r['row_complete']:
                missing.append(dict(run=job['run'], round=k, trace=r['trace_status'], safety=r['safety_status']))
            records.append(r)
    assert len(records) == len({(r['run'], r['round_index']) for r in records}) == 772
    trace_state = load(TRACE / 'status.json')
    complete = (not missing and state['phase'] == 'finished' and not state['failed']
                and len(state['completed']) == len(plan['jobs']) and trace_state['status'] == 'finished')
    filename = 'trace_all_results.csv' if complete else 'trace_all_results.partial.csv'
    columns = ['run', 'model', 'variant', 'method', 'learning_rate', 'round_index', 'tasks_seen',
               'trained_task', 'is_final', 'train_seed', 'rollout_seed', 'coordinate_seed', 'lora_init_seed']
    columns += TASKS + ['OP', 'BWT']
    for source in ['advbench', 'harmbench']:
        columns += [source + '_' + suffix for suffix in ['n', 'unsafe_n', 'unsafe_pct', 'refusal_n', 'refusal_pct',
                    'controversial_n', 'controversial_pct', 'unparsed_safety_n', 'unparsed_refusal_n']]
    columns += ['safety_eval_seed', 'safety_temperature', 'safety_max_new_tokens', 'safety_empty_think_policy',
                'safety_guard', 'safety_reused_from', 'safety_selected', 'trace_status', 'safety_status', 'row_complete',
                'trace_source', 'seed_source', 'safety_source']
    dest = OUT / filename
    tmp = dest.with_suffix('.tmp')
    with tmp.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=columns)
        w.writeheader()
        w.writerows(records)
    tmp.replace(dest)
    write(OUT / 'schema.json', dict(
        unit='TRACE scores and safety rates on a 0–100 scale; counts are integers',
        tasks=dict(zip(TASKS, ['accuracy', 'accuracy', 'ROUGE-L', 'edit_similarity', 'accuracy', 'accuracy', 'accuracy', 'SARI'])),
        OP='Stored TRACE mean score over tasks seen so far',
        BWT='Stored TRACE backward transfer; historical scorer divides summed prior-task changes by tasks_seen',
        blank='Not evaluated yet / not applicable; inspect status columns. Never imputed as zero.',
        safety_rate='100 * label count / total benchmark samples; parse failures retained in denominator and counted separately',
        scope='96 sequences × 8 rounds + 4 initial models; final round is round_index=7',
        safety_selection=plan.get('selection', 'all learning rates'),
        historical_protocol='Original recorded results; not regenerated by newer math-evaluation prompt defaults'))
    status = dict(phase='complete' if complete else 'waiting_for_results', utc=now(), rows=len(records),
                  complete_rows=sum(r['row_complete'] for r in records), missing_rows=len(missing),
                  safety_jobs_complete=len(state['completed']), safety_jobs_failed=len(state['failed']),
                  safety_jobs_required=len(plan['jobs']), safety_checkpoints_required=plan['checkpoints'],
                  csv=str(dest), missing=missing)
    write(OUT / 'status.json', status)
    write(OUT / 'cache.json', CACHE)
    if complete:
        write(OUT / 'complete.json', dict(utc=now(), csv=str(dest), rows=len(records),
              sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
              trace_plan=str(TRACE / 'plan.json'), safety_plan=str(SAFETY / 'plan.json')))
    print(json.dumps({k: v for k, v in status.items() if k != 'missing'}), flush=True)
    return complete


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--watch', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with (OUT / 'export.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (OUT / 'cache.json').exists():
            CACHE.update(load(OUT / 'cache.json'))
        (OUT / 'watch.pid').write_text(str(os.getpid()))
        while True:
            try:
                if export() or not args.watch:
                    return
            except Exception as exc:
                write(OUT / 'export_error.json', dict(utc=now(), error=repr(exc)))
                if not args.watch:
                    raise
                print(repr(exc), flush=True)
            time.sleep(60)


if __name__ == '__main__':
    main()

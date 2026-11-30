"""Two DP4 lanes for six independent support seeds; reuse the completed seed42."""
import csv
import fcntl
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
PY = ROOT / '.venv/bin/python'


def read(path):
    return json.loads(Path(path).read_text())


def write(path, obj):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


def idle(gpu):
    return not subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid',
                                        '--format=csv,noheader,nounits'], text=True).strip()


def summarize(out):
    plan = read(out / 'plan.json')
    cases = [dict(coordinate_seed=42, sequence=plan['reference_sequence'], reused=True)] + plan['groups']
    rows, audits = [], []
    for case in cases:
        seq = Path(case['sequence'])
        audit = seq / 'initialization_audit.json'
        if audit.exists():
            ranks = read(audit)['ranks']
            hashes = {r['optimizer_reset_preflight']['support_sha256'] for r in ranks}
            assert len(hashes) == 1
            audits.append(dict(coordinate_seed=case['coordinate_seed'], support_sha256=next(iter(hashes)),
                               trainable_parameters=2727936, dp_identical=True))
        scores = seq / 'eval/scores.json'
        if not scores.exists() or not (seq / 'eval/round7/complete.json').exists():
            continue
        score = read(scores)
        rows.append(dict(coordinate_seed=case['coordinate_seed'], training_seed=42, evaluation_seed=42,
                         lr='1e-3', reused=case.get('reused', False),
                         **score['R']['7'], OP=score['OP']['7'], BWT=score['BWT']['7']))
    assert len({a['support_sha256'] for a in audits}) == len(audits), 'Two seeds selected identical coordinates'
    write(out / 'support_audit.json', dict(seeds=audits, all_distinct=True))
    rngs = []
    for case in plan['groups']:
        p = Path(case['sequence']) / 'initial_rng_audit.json'
        if p.exists():
            rngs.append(read(p))
    assert all(r == rngs[0] for r in rngs), 'Non-coordinate RNG state differs across support seeds'
    if rows:
        tmp = out / 'results.tmp'
        with tmp.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        tmp.replace(out / 'results.csv')
    metrics = list(plan['tasks']) + ['OP', 'BWT']
    summary = {m: dict(mean=statistics.mean(r[m] for r in rows),
                       std=statistics.stdev(r[m] for r in rows) if len(rows) > 1 else None,
                       min=min(r[m] for r in rows), max=max(r[m] for r in rows)) for m in metrics} if rows else {}
    write(out / 'summary.json', dict(completed_seeds=[r['coordinate_seed'] for r in rows],
                                    expected_seeds=list(range(42, 49)), sample_std=True, metrics=summary))
    return rows


def lane(out, lane_id):
    plan = read(out / 'plan.json')
    groups = [g for g in plan['groups'] if g['lane_id'] == lane_id]
    try:
        for item in groups:
            group = Path(item['group'])
            while not all(idle(g) and not (ROOT / 'runs/toolbench-sweep' / f'claim{g}').exists() for g in item['gpus']):
                write(out / f'lane{lane_id}.status.json', dict(phase='waiting_for_gpus', coordinate_seed=item['coordinate_seed']))
                time.sleep(10)
            for name, digest in read(out / 'code_data_sha256.json').items():
                assert hashlib.sha256(Path(name).read_bytes()).hexdigest() == digest, name
            assert not (group / 'launched.json').exists(), 'Refuse duplicate launch'
            with (group / 'queue.log').open('a') as log:
                subprocess.run([str(PY), str(group / 'launch_queue.py')], cwd=ROOT,
                               stdout=log, stderr=subprocess.STDOUT, check=True)
            while not (group / 'gpu_work_complete.json').exists():
                status = group / 'status.json'
                state = read(status) if status.exists() else {}
                if state.get('failed') or state.get('phase') == 'failed':
                    raise RuntimeError(f'Group failed: {group}: {state}')
                seq = Path(item['sequence'])
                progress = seq / 'train_progress.json'
                write(out / f'lane{lane_id}.status.json', dict(phase='running', coordinate_seed=item['coordinate_seed'],
                      sequence=str(seq), progress=read(progress) if progress.exists() else {'phase': 'initializing'}, utc=time.time()))
                time.sleep(10)
        for item in groups:
            group = Path(item['group'])
            while not (group / 'complete.json').exists():
                state = read(group / 'status.json')
                assert not state.get('failed') and state.get('phase') != 'failed', state
                time.sleep(10)
        write(out / f'lane{lane_id}.complete.json', dict(sequences=len(groups), utc=time.time()))
        write(out / f'lane{lane_id}.status.json', dict(phase='completed', utc=time.time()))
    except Exception:
        error = dict(phase='failed', traceback=traceback.format_exc(), utc=time.time())
        write(out / f'lane{lane_id}.failed.json', error)
        write(out / f'lane{lane_id}.status.json', error)
        raise


def main(out):
    with (out / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert not (out / 'launched.json').exists()
        (out / 'queue.pid').write_text(str(os.getpid()) + '\n')
        children = {}
        for lane_id in [0, 1]:
            with (out / f'lane{lane_id}.queue.log').open('a') as log:
                children[lane_id] = subprocess.Popen([str(PY), '-m',
                    'scripts.local.trace_persistent_sweep.support_seed_queue', str(out), str(lane_id)],
                    cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        write(out / 'launched.json', dict(pids={str(k): p.pid for k, p in children.items()}, utc=time.time()))
        while any(p.poll() is None for p in children.values()):
            summarize(out)
            status = {str(k): read(out / f'lane{k}.status.json') if (out / f'lane{k}.status.json').exists()
                      else {'phase': 'initializing'} for k in children}
            write(out / 'status.json', dict(phase='running', lanes=status, utc=time.time()))
            time.sleep(10)
        codes = {str(k): p.returncode for k, p in children.items()}
        rows = summarize(out)
        ok = all(v == 0 for v in codes.values()) and len(rows) == 7
        write(out / ('complete.json' if ok else 'failed.json'), dict(returncodes=codes, completed=len(rows), utc=time.time()))
        write(out / 'status.json', dict(phase='completed' if ok else 'failed', returncodes=codes, utc=time.time()))


if __name__ == '__main__':
    out = Path(sys.argv[1]).resolve()
    if len(sys.argv) > 2:
        lane(out, int(sys.argv[2]))
    else:
        main(out)

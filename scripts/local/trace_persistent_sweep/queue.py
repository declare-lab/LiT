"""Two independent DP4 persistent-adapter lanes; CPU packing never gates GPUs."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
PY = ROOT/'.venv/bin/python'


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2)+'\n')
    tmp.replace(path)


def gpu_idle(gpu):
    return not subprocess.check_output(['nvidia-smi', '-i', str(gpu),
        '--query-compute-apps=pid', '--format=csv,noheader,nounits'], text=True).strip()


def wait_available(out, method, gpus, prior):
    while True:
        # The previous independent sweep has finished GPU work but may still
        # hold its claims while waiting for CPU archival. Release only its
        # explicitly identified claims, after both selected test jobs finish.
        finished = all((prior/'selected_test'/method/k/'complete.json').exists()
                       for k in ['own', 'merged'])
        if finished and all(gpu_idle(g) for g in gpus):
            for g in gpus:
                c = ROOT/'runs/toolbench-sweep'/f'claim{g}'
                owner = c/'independent_trace_owner.json'
                if owner.exists():
                    info = json.loads(owner.read_text())
                    if info['queue'] == str(prior) and info['method'] == method:
                        write(out/f'released_previous_gpu{g}.json',
                              dict(previous_owner=info, completed_tests=True, idle=True, utc=time.time()))
                        owner.unlink()
                        c.rmdir()
        if all(not (ROOT/'runs/toolbench-sweep'/f'claim{g}').exists() for g in gpus):
            if all(gpu_idle(g) for g in gpus):
                return
        time.sleep(10)


def lane(out, method):
    with (out/f'{method}.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan = json.loads((out/'plan.json').read_text())
        groups = [g for g in plan['groups'] if g['method']==method]
        gpus = list(range(4)) if method=='lora' else list(range(4,8))
        try:
            for item in groups:
                group = Path(item['group'])
                write(out/f'{method}.status.json', dict(phase='waiting_for_gpus', lr=item['lr']))
                wait_available(out, method, gpus, Path(plan['prior_experiment']))
                for name, digest in json.loads((out/'code_sha256.json').read_text()).items():
                    assert hashlib.sha256(Path(name).read_bytes()).hexdigest()==digest, name
                assert not (group/'launched.json').exists(), 'Refuse duplicate launch'
                with (group/'queue.log').open('a') as log:
                    subprocess.run([str(PY), str(group/'launch_queue.py')], cwd=ROOT,
                                   stdout=log, stderr=subprocess.STDOUT, check=True)
                while not (group/'gpu_work_complete.json').exists():
                    p = group/'status.json'
                    state = json.loads(p.read_text()) if p.exists() else {}
                    if state.get('failed') or state.get('phase')=='failed':
                        raise RuntimeError(f'Group failed: {group}: {state}')
                    seq = Path(item['sequence'])
                    p = seq/'train_progress.json'
                    progress = json.loads(p.read_text()) if p.exists() else {'phase':'initializing'}
                    write(out/f'{method}.status.json', dict(phase='running', lr=item['lr'],
                          sequence=str(seq), progress=progress, utc=time.time()))
                    time.sleep(10)
            write(out/f'{method}.status.json', dict(phase='gpu_work_completed_waiting_for_archives', utc=time.time()))
            for item in groups:
                group = Path(item['group'])
                while not (group/'complete.json').exists():
                    p = group/'status.json'
                    state = json.loads(p.read_text()) if p.exists() else {}
                    if state.get('failed') or state.get('phase')=='failed':
                        raise RuntimeError(f'Background archive failed: {group}: {state}')
                    time.sleep(10)
            write(out/f'{method}.complete.json', dict(sequences=len(groups), utc=time.time()))
            write(out/f'{method}.status.json', dict(phase='completed', utc=time.time()))
        except Exception:
            error = dict(phase='failed', traceback=traceback.format_exc(), utc=time.time())
            write(out/f'{method}.failed.json', error)
            write(out/f'{method}.status.json', error)
            raise


def main():
    out = Path(sys.argv[1]).resolve()
    if len(sys.argv)>2:
        return lane(out, sys.argv[2])
    with (out/'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (out/'launched.json').exists()
        children = {}
        for m in ['lora','delta']:
            with (out/f'{m}.queue.log').open('a') as log:
                children[m] = subprocess.Popen([str(PY), '-m',
                    'scripts.local.trace_persistent_sweep.queue', str(out), m], cwd=ROOT,
                    stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                    start_new_session=True)
        write(out/'launched.json', dict(pids={m:p.pid for m,p in children.items()}, utc=time.time()))
        while any(p.poll() is None for p in children.values()):
            time.sleep(10)
        codes = {m:p.returncode for m,p in children.items()}
        write(out/('complete.json' if all(c==0 for c in codes.values()) else 'failed.json'),
              dict(returncodes=codes, utc=time.time(), sequences=16))


if __name__ == '__main__':
    main()

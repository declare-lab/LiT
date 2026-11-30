"""Resume only selected best-LR safety jobs, adopting retained active workers."""
import fcntl
import hashlib
import os
import shutil
import subprocess
import time

import psutil

import trace_safety_queue as q


class AdoptedWorker:
    def __init__(self, pid, run):
        self.pid = pid
        self.run = run
        self.process = psutil.Process(pid)
        assert run in ' '.join(self.process.cmdline())

    def poll(self):
        try:
            if self.process.is_running() and self.process.status() != psutil.STATUS_ZOMBIE:
                return None
        except psutil.NoSuchProcess:
            pass
        return 0 if (q.OUT / 'results' / self.run / 'complete.json').exists() else 1


def main():
    with (q.OUT / 'queue.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (q.OUT / 'queue.pid').write_text(str(os.getpid()))
        plan = q.load(q.OUT / 'plan.json')
        assert len(plan['jobs']) == 12 and plan['checkpoints'] == 68
        for path, sha in plan['hashes'].items():
            assert hashlib.sha256(q.Path(path).read_bytes()).hexdigest() == sha, path
        state = q.load(q.OUT / 'status.json')
        procs = {}
        for gpu, entry in state['running'].items():
            run = entry['job']['run']
            procs[int(gpu)] = (AdoptedWorker(entry['pid'], run), entry['job'])
        claims = q.ROOT / 'runs/toolbench-sweep'
        while True:
            for gpu, (proc, job) in list(procs.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                success = rc == 0 and (q.OUT / 'results' / job['run'] / 'complete.json').exists()
                state['completed' if success else 'failed'].append(dict(job, finished_utc=q.now(), exit_code=rc))
                claim = claims / f'claim{gpu}'
                owner = claim / 'safety_union_owner.json'
                if owner.exists():
                    assert q.load(owner)['run'] == job['run']
                    owner.unlink()
                    if not list(claim.iterdir()):
                        claim.rmdir()
                del state['running'][str(gpu)]
                del procs[gpu]
            if not (q.OUT / 'STOP').exists() and shutil.disk_usage(q.ROOT).free > 250 * 2**30:
                for gpu in range(8):
                    if gpu in procs or not state['pending']:
                        continue
                    free = subprocess.run(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid',
                                           '--format=csv,noheader'], capture_output=True, text=True)
                    if free.returncode or free.stdout.strip():
                        continue
                    claim = claims / f'claim{gpu}'
                    try:
                        claim.mkdir()
                    except FileExistsError:
                        continue
                    job = state['pending'].pop(0)
                    q.write(claim / 'safety_union_owner.json', dict(run=job['run'], queue=str(q.OUT)))
                    with (q.OUT / (job['run'] + '.log')).open('a') as log:
                        proc = subprocess.Popen([str(q.PY), str(q.SCRIPT), 'worker', job['run'], str(gpu)],
                            cwd=q.ROOT, stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                            start_new_session=True, env=dict(os.environ, OMP_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false'))
                    procs[gpu] = (proc, job)
                    state['running'][str(gpu)] = dict(job=job, pid=proc.pid, started_utc=q.now())
            state.update(utc=q.now(), phase='running' if procs else 'waiting_for_resources')
            if not state['pending'] and not procs:
                state['phase'] = 'finished_with_errors' if state['failed'] else 'finished'
            q.write(q.OUT / 'status.json', state)
            if state['phase'].startswith('finished'):
                return
            time.sleep(15)


if __name__ == '__main__':
    main()

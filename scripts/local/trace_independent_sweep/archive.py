"""CPU-only verified archives, independent of GPU training/validation lanes."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

from scripts.local.trace_independent_sweep.queue import ROOT, PY, write


def launch_archive(sweep, method, lr):
    out = sweep/'candidates'/f'{method}-{lr}'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='2', PYTHONPATH=str(ROOT))
    with (out/'archive.log').open('a') as log:
        p = subprocess.Popen([str(PY), '-m', 'scripts.local.trace_independent_sweep.archive',
                              str(sweep), method, lr], cwd=ROOT, env=env,
                             stdin=subprocess.DEVNULL, stdout=log,
                             stderr=subprocess.STDOUT, start_new_session=True)
    write(out/'archive_launched.json', dict(pid=p.pid, utc=time.time()))


def archive(sweep, method, lr):
    import torch
    from scripts.local.tools import trace_compact_checkpoints as compact
    torch.set_num_threads(2)
    out = sweep/'candidates'/f'{method}-{lr}'
    plan = json.loads((sweep/'plan.json').read_text())
    job = next(j for j in plan['jobs'] if j['method']==method and j['lr']==lr)
    # At most one archive per method; avoid unbounded filesystem/CPU pressure.
    with (sweep/f'{method}.archive.lock').open('a') as lane_lock:
        fcntl.flock(lane_lock, fcntl.LOCK_EX)
        if (out/'archive_complete.json').exists():
            return
        try:
            seq = Path(job['sequence'])
            for k in range(len(job['tasks'])):
                write(out/'archive_status.json', dict(phase='packing', round=k, utc=time.time()))
                folder = seq.parent/f'{seq.name}-round{k}'
                proof = compact.pack(folder) if method=='lora' else compact.pack_delta(folder, job['model'])
                write(folder/'archive_complete.json', proof)
                compact.prune(folder)
            write(out/'archive_complete.json', dict(utc=time.time(), rounds=len(job['tasks'])))
            write(out/'archive_status.json', dict(phase='completed', utc=time.time()))
        except Exception:
            write(out/'archive_failed.json', dict(utc=time.time(), traceback=traceback.format_exc()))
            write(out/'archive_status.json', dict(phase='failed', utc=time.time()))
            raise


def wait_for_archives(sweep, method):
    """Called after GPU work ends so final success includes archival success."""
    import psutil
    for launch in sorted((sweep/'candidates').glob(f'{method}-*/archive_launched.json')):
        out = launch.parent
        while not (out/'archive_complete.json').exists():
            if (out/'archive_failed.json').exists():
                raise RuntimeError(f'Archive failed: {out}')
            pid = json.loads(launch.read_text())['pid']
            if not psutil.pid_exists(pid) or psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                # Recheck completion after process exit to avoid a publication race.
                if (out/'archive_complete.json').exists():
                    break
                raise RuntimeError(f'Archive worker exited without completion: {out}')
            time.sleep(10)


if __name__ == '__main__':
    archive(Path(sys.argv[1]).resolve(), sys.argv[2], sys.argv[3])

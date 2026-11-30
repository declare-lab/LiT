"""Two independent four-GPU lanes; preserve existing GPU claims and experiments."""
import fcntl
import hashlib
import json
import os
import signal
import subprocess
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PY = ROOT / '.venv/bin/python'


def write(p, data):
    tmp = p.with_suffix('.tmp'); tmp.write_text(json.dumps(data, indent=2)+'\n'); tmp.replace(p)


def launch(cmd, log, env):
    with log.open('a') as f:
        return subprocess.Popen(cmd, cwd=ROOT, env=env, stdin=subprocess.DEVNULL,
                                stdout=f, stderr=subprocess.STDOUT, start_new_session=True)


def stop(p):
    import psutil
    if p.poll() is not None: return
    try: children = psutil.Process(p.pid).children(recursive=True)
    except psutil.NoSuchProcess: children = []
    for c in reversed(children):
        try: c.terminate()
        except psutil.NoSuchProcess: pass
    try: os.killpg(p.pid, signal.SIGTERM)
    except ProcessLookupError: pass


def lane(out, method):
    claims = []; active = None
    plan = json.loads((out/'plan.json').read_text())
    jobs = [j for j in plan['jobs'] if j['method']==method]; gpus = jobs[0]['gpus']
    status = out/f'{method}.status.json'
    with (out/f'{method}.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            write(status, dict(phase='waiting_for_gpus', gpus=gpus))
            while True:
                if not any((ROOT/'runs/toolbench-sweep'/f'claim{g}').exists() for g in gpus):
                    busy = [subprocess.check_output(['nvidia-smi','-i',str(g),'--query-compute-apps=pid','--format=csv,noheader'], text=True).strip() for g in gpus]
                    if not any(busy): break
                time.sleep(10)
            for g in gpus:
                c = ROOT/'runs/toolbench-sweep'/f'claim{g}'; c.mkdir(); claims.append(c)
                write(c/'independent_trace_owner.json',dict(queue=str(out),method=method,gpu=g,pid=os.getpid()))
            write(out/f'{method}.launched.json',dict(gpus=gpus,pid=os.getpid(),utc=time.time()))
            for job in jobs:
                for path, sha in json.loads((out/'code_sha256.json').read_text()).items():
                    assert hashlib.sha256(Path(path).read_bytes()).hexdigest()==sha, path
                seq = Path(job['sequence'])
                if not job['reuse_training']:
                    assert not (seq/'training_complete.json').exists()
                    env = dict(os.environ, TRACE_SEQUENCE=str(seq), TRACE_EXPECTED_PARAMS=str(job['trainable_parameters']),
                               SLIME_RESIDENT_DP='4',SEED='42',DELTA_SEED='42',RAW_SFT='1',DENSITY=str(job['density']),LORA_RANK='1',
                               SFT_DATA=str(Path(job['data']).relative_to(ROOT/'data')/'round0'),RUN_NAME=seq.name+'-round0',INIT_DIR=job['model'],
                               SAVE_HF=str(seq.parent/(seq.name+'-round0')/'hf'),SAVE_ADAPTER_ONLY='1',RECOMPUTE='1',MAX_TOKENS_PER_GPU='12288',
                               MODEL_CFG=job['model_cfg'],ROLLOUT_FN='scripts.local.continual.cached_sft_rollout.generate_rollout')
                    for k in ['LOAD_DIR','TOOL_KEY','NO_SHUFFLE','SLIME_DELTA_RL_OVERRIDE','SLIME_DELTA_RL_EVAL_LAYERS']: env.pop(k,None)
                    active = launch(['bash',str(out/'launcher_dp4.sh'),method,'128',job['lr'],','.join(map(str,gpus)),str(job['lane']),'25000'],seq/'launcher.log',env)
                    write(seq/'process.json',dict(pid=active.pid,lr=job['lr'],gpus=gpus))
                    while active.poll() is None:
                        p = seq/'train_progress.json'
                        progress = json.loads(p.read_text()) if p.exists() else {'phase':'initializing'}
                        write(status,dict(phase='training',lr=job['lr'],progress=progress,pid=active.pid,utc=time.time()))
                        time.sleep(10)
                    assert active.returncode==0, f'{method} {job["lr"]} training failed'
                assert (seq/'training_complete.json').exists()
                active = launch([str(PY),'-m','scripts.local.trace_independent_sweep.postprocess',str(out),method,job['lr']],out/f'{method}-{job["lr"]}.validation.log',dict(os.environ,PYTHONPATH=str(ROOT),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'))
                while active.poll() is None:
                    p = out/'candidates'/f'{method}-{job["lr"]}'/'status.json'
                    progress = json.loads(p.read_text()) if p.exists() else {'phase':'initializing'}
                    write(status,dict(phase='validation',lr=job['lr'],progress=progress,utc=time.time()))
                    time.sleep(10)
                assert active.returncode==0, f'{method} {job["lr"]} validation failed'
            write(status,dict(phase='selecting_and_testing'))
            active = launch([str(PY),'-m','scripts.local.trace_independent_sweep.select_test',str(out),method],out/f'{method}.selected_test.log',dict(os.environ,PYTHONPATH=str(ROOT),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'))
            assert active.wait()==0, f'{method} selected test failed'
            write(status,dict(phase='completed',utc=time.time()))
        except Exception:
            write(out/f'{method}.failed.json',dict(traceback=traceback.format_exc(),utc=time.time()))
            write(status,dict(phase='failed'))
            if active is not None: stop(active)
            raise
        finally:
            for c in claims:
                owner = c/'independent_trace_owner.json'
                if owner.exists() and json.loads(owner.read_text())['queue']==str(out): owner.unlink(); c.rmdir()


def main():
    out = Path(sys.argv[1]).resolve()
    if len(sys.argv)>2: return lane(out, sys.argv[2])
    with (out/'queue.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert json.loads((out/'preflight.json').read_text())['passed']
        assert not (out/'launched.json').exists()
        (out/'queue.pid').write_text(str(os.getpid())+'\n')
        workers = {m:launch([str(PY),'-m','scripts.local.trace_independent_sweep.queue',str(out),m],out/f'{m}.queue.log',dict(os.environ)) for m in ['lora','delta']}
        write(out/'launched.json',dict(pids={m:p.pid for m,p in workers.items()},utc=time.time()))
        while True:
            states = {}
            for m,p in workers.items():
                f=out/f'{m}.status.json'; states[m]=json.loads(f.read_text()) if f.exists() else {'phase':'starting'}
                if p.poll() not in [None,0]: states[m]['phase']='failed'
            write(out/'status.json',dict(phase='running' if any(p.poll() is None for p in workers.values()) else 'finished',methods=states,utc=time.time()))
            if all(p.poll() is not None for p in workers.values()):break
            time.sleep(10)
        if all(p.returncode==0 for p in workers.values()):write(out/'complete.json',dict(methods=2,new_training_sequences=8,utc=time.time()))
        else:write(out/'failed.json',dict(returncodes={m:p.returncode for m,p in workers.items()}))


if __name__ == '__main__': main()

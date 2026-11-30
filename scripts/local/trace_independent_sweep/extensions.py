"""Consume newly appended jobs before final selection, without restarting training."""
import json
import fcntl
import sys
import os
import time
from pathlib import Path
from scripts.local.trace_independent_sweep.queue import ROOT, PY, launch, stop, write


def _run_pending(out, method):
    plan = json.loads((out/'plan.json').read_text())
    for job in plan['jobs']:
        if job['method'] != method or not job.get('appended_before_selection'): continue
        candidate = out/'candidates'/f'{method}-{job["lr"]}'
        if (candidate/'complete.json').exists(): continue
        # The original queue still owns this lane while awaiting this process.
        for gpu in job['gpus']:
            owner = json.loads((ROOT/'runs/toolbench-sweep'/f'claim{gpu}'/'independent_trace_owner.json').read_text())
            assert owner['queue'] == str(out) and owner['method'] == method
        seq = Path(job['sequence']); active = None
        try:
            if not (seq/'training_complete.json').exists():
                assert not (seq.parent/f'{seq.name}-round0'/'test_nll.jsonl').exists(), 'Partial training requires explicit recovery'
                env = dict(os.environ, TRACE_SEQUENCE=str(seq),TRACE_EXPECTED_PARAMS=str(job['trainable_parameters']),
                           SLIME_RESIDENT_DP='4',SEED='42',DELTA_SEED='42',RAW_SFT='1',DENSITY=str(job['density']),LORA_RANK='1',
                           SFT_DATA=str(Path(job['data']).relative_to(ROOT/'data')/'round0'),RUN_NAME=seq.name+'-round0',INIT_DIR=job['model'],
                           SAVE_HF=str(seq.parent/(seq.name+'-round0')/'hf'),SAVE_ADAPTER_ONLY='1',RECOMPUTE='1',MAX_TOKENS_PER_GPU='12288',
                           MODEL_CFG=job['model_cfg'],ROLLOUT_FN='scripts.local.continual.cached_sft_rollout.generate_rollout')
                for k in ['LOAD_DIR','TOOL_KEY','NO_SHUFFLE','SLIME_DELTA_RL_OVERRIDE','SLIME_DELTA_RL_EVAL_LAYERS']: env.pop(k,None)
                active = launch(['bash',str(out/'launcher_dp4.sh'),method,'128',job['lr'],','.join(map(str,job['gpus'])),str(job['lane']),'25000'],seq/'launcher.log',env)
                write(seq/'process.json',dict(pid=active.pid,lr=job['lr'],gpus=job['gpus']))
                while active.poll() is None:
                    p=seq/'train_progress.json'; progress=json.loads(p.read_text()) if p.exists() else {'phase':'initializing'}
                    write(out/f'{method}.status.json',dict(phase='training',lr=job['lr'],progress=progress,appended=True,utc=time.time()))
                    time.sleep(10)
                assert active.returncode==0, f'Appended {method} {job["lr"]} training failed'
            active=launch([str(PY),'-m','scripts.local.trace_independent_sweep.postprocess',str(out),method,job['lr']],out/f'{method}-{job["lr"]}.validation.log',dict(os.environ,PYTHONPATH=str(ROOT),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2'))
            while active.poll() is None:
                p=candidate/'status.json';progress=json.loads(p.read_text()) if p.exists() else {'phase':'initializing'}
                write(out/f'{method}.status.json',dict(phase='validation',lr=job['lr'],progress=progress,appended=True,utc=time.time()))
                time.sleep(10)
            assert active.returncode==0, f'Appended {method} {job["lr"]} validation failed'
            write(seq/'extension_complete.json',dict(method=method,lr=job['lr'],utc=time.time()))
        except Exception:
            if active is not None: stop(active)
            raise
    write(out/f'{method}.status.json',dict(phase='selecting_and_testing',utc=time.time()))


def run_pending(out, method):
    # Both the live-queue handoff and final selection can reach this function.
    # Serialize them so no candidate can train twice on the same GPU lane.
    with (out/f'{method}.extensions.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _run_pending(out, method)


if __name__ == '__main__':
    import traceback
    out, method = Path(sys.argv[1]).resolve(), sys.argv[2]
    try:
        # Existing postprocessors keep running untouched. Their score file is
        # published only after all GPU validation workers have returned.
        candidate = out/'candidates'/f'{method}-5e-5'
        while not (candidate/'scores.json').exists():
            if (out/f'{method}.failed.json').exists():
                raise RuntimeError('Original lane failed before validation finished')
            time.sleep(5)
        write(out/f'{method}.early_extensions_started.json', dict(utc=time.time(), pid=os.getpid()))
        run_pending(out, method)
    except Exception:
        write(out/f'{method}.early_extensions_failed.json',dict(utc=time.time(),traceback=traceback.format_exc()))
        raise

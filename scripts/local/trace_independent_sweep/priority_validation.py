"""Complete reused 2e-4 validations alongside training with bounded GPU memory."""
import fcntl
import json
import os
import sys
import time
import traceback
from pathlib import Path
from scripts.local.trace_independent_sweep.queue import ROOT, PY, launch, stop, write


def main():
    out=Path(sys.argv[1]).resolve(); workers={}
    with (out/'priority_validation.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (out/'priority_validation_launched.json').exists()
        try:
            for method in ['lora','delta']:
                env=dict(os.environ,PYTHONPATH=str(ROOT),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2',
                         TRACE_EVAL_MEMORY_FRACTION='.30',TRACE_EVAL_TORCH_CAP_GIB='48')
                workers[method]=launch([str(PY),'-m','scripts.local.trace_independent_sweep.postprocess',str(out),method,'2e-4'],out/f'{method}-2e-4.priority.log',env)
            write(out/'priority_validation_launched.json',dict(pids={m:p.pid for m,p in workers.items()},sglang_memory_fraction=.30,torch_cap_gib=48,utc=time.time()))
            while True:
                states={}
                for method,p in workers.items():
                    assert p.poll() in [None,0],f'{method} priority validation failed'
                    f=out/'candidates'/f'{method}-2e-4'/'status.json'
                    states[method]=json.loads(f.read_text()) if f.exists() else {'phase':'initializing'}
                done=all(p.poll()==0 for p in workers.values())
                write(out/'priority_validation_status.json',dict(phase='completed' if done else 'running',methods=states,utc=time.time()))
                if done: break
                time.sleep(10)
            write(out/'priority_validation_complete.json',dict(methods=['lora','delta'],lr='2e-4',utc=time.time()))
        except Exception:
            write(out/'priority_validation_failed.json',dict(traceback=traceback.format_exc(),utc=time.time()))
            for p in workers.values():stop(p)
            raise


if __name__=='__main__':main()

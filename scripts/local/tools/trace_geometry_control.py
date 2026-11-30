"""Supervise the already-authorized paired training and all offline geometry jobs."""
import fcntl
import hashlib
import json
import os
import subprocess
import time
import traceback
import psutil

from scripts.local.tools.trace_geometry_eval import ROOT,OUT,write
from scripts.local.trace_pipeline.common import env,idle,start,stop
PY=ROOT/'.venv/bin/python'


def status(phase,**data):
    write(OUT/'status.json',dict(phase=phase,utc=time.time(),**data))


def run(command,log,environment):
    proc=start(command,log,environment)
    code=proc.wait()
    if code:raise RuntimeError(f'Exited {code}: {log}')


def main():
    children=[]
    with (OUT/'controller.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(OUT/'controller.json',dict(pid=os.getpid()))
        for gpu in range(8):
            owner=ROOT/f'runs/toolbench-sweep/claim{gpu}/geometry_owner.json'
            assert json.loads(owner.read_text())['queue']==str(OUT)
            write(owner,dict(queue=str(OUT),pid=os.getpid(),gpu=gpu))
        try:
            while not all((OUT/m/'complete.json').exists() for m in ['lora','delta']):
                progress={}
                for m in ['lora','delta']:
                    p=OUT/m/'progress.json'
                    progress[m]=json.loads(p.read_text()) if p.exists() else dict(step=0,phase='initializing')
                    pid=json.loads((OUT/m/'process.json').read_text())['pid']
                    if not (OUT/m/'complete.json').exists() and (not psutil.pid_exists(pid) or psutil.Process(pid).status()==psutil.STATUS_ZOMBIE):
                        raise RuntimeError(f'{m} training exited before completion')
                status('training',progress=progress);time.sleep(10)
            while not all(idle(g) for g in range(8)):time.sleep(5)
            status('preparing_probes')
            if not (OUT/'probe_plan.json').exists():
                run([PY,'-m','scripts.local.tools.trace_geometry_eval','prepare'],OUT/'prepare.log',env())
            spectra=None
            if not (OUT/'spectra.json').exists():
                spectra=start([PY,'-m','scripts.local.tools.trace_geometry_report','spectra'],OUT/'spectra.log',env());children.append(spectra)
            status('probe_smoke')
            if not (OUT/'probe_smoke.json').exists():
                run([PY,'-m','scripts.local.tools.trace_geometry_eval','smoke'],OUT/'smoke.log',env('0'))
            status('evaluating')
            workers=[start([PY,'-m','scripts.local.tools.trace_geometry_eval','worker'],OUT/f'worker{gpu}.log',env(str(gpu))) for gpu in range(8)]
            children.extend(workers)
            write(OUT/'workers.json',[dict(gpu=g,pid=p.pid) for g,p in enumerate(workers)])
            while any(p.poll() is None for p in workers):
                failed=[p.returncode for p in workers if p.poll() not in (None,0)]
                if failed:raise RuntimeError(f'Evaluation worker failed: {failed}')
                files=list((OUT/'results').glob('*.json'))
                completed=sum(json.loads(p.read_text()).get('complete',False) for p in files)
                status('evaluating',completed=completed,total=20,
                       evaluated_conditions=sum(len(json.loads(p.read_text()).get('measurements',[])) for p in files))
                time.sleep(15)
            assert all(p.returncode==0 for p in workers)
            if spectra is not None:
                assert spectra.wait()==0,'Spectrum extraction failed'
            status('plotting')
            run([PY,'-m','scripts.local.tools.trace_geometry_report','report'],OUT/'report.log',env())
            status('completed',figures=str(OUT/'figures'))
        except BaseException:
            status('failed',traceback=traceback.format_exc())
            raise
        finally:
            for proc in children:
                if proc.poll() is None:stop(proc)
            for gpu in range(8):
                claim=ROOT/f'runs/toolbench-sweep/claim{gpu}';owner=claim/'geometry_owner.json'
                if idle(gpu) and owner.exists() and json.loads(owner.read_text())['queue']==str(OUT):
                    owner.unlink();claim.rmdir()


if __name__=='__main__':main()

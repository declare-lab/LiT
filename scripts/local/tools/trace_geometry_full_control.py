"""Finish Full geometry on cached weights; yield GPUs to requested 4B validation."""
import fcntl
import json
import os
import time
import traceback
import psutil
from scripts.local.tools.trace_geometry_full_eval import ROOT,OUT,write
from scripts.local.trace_pipeline.common import env,idle,start,stop
PY=ROOT/'.venv/bin/python'
WAIT=ROOT/'runs/trace-4b-single-validation-selection-20261124'


def status(phase,**data):write(OUT/'status.json',dict(phase=phase,utc=time.time(),**data))

def main():
    children=[];owned=[]
    with (OUT/'controller.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        write(OUT/'controller.json',dict(pid=os.getpid()))
        def run(command,log,environment):
            p=start(command,log,environment);children.append(p)
            assert p.wait()==0,f'Failed: {log}'
        try:
            process=OUT/'full/process.json'
            if not (OUT/'full/complete.json').exists():
                training=json.loads(process.read_text())
                for gpu in training['gpus']:
                    claim=ROOT/f'runs/toolbench-sweep/claim{gpu}'
                    owner=claim/'geometry_full_owner.json'
                    assert json.loads(owner.read_text())['queue']==str(OUT)
                    write(owner,dict(queue=str(OUT),pid=os.getpid(),training_pid=training['pid'],gpu=gpu));owned.append(gpu)
                while not (OUT/'full/complete.json').exists():
                    pid=training['pid']
                    assert psutil.pid_exists(pid) and psutil.Process(pid).status()!=psutil.STATUS_ZOMBIE,'Full training exited before completion'
                    progress=OUT/'full/progress.json'
                    status('training',progress=json.loads(progress.read_text()) if progress.exists() else {'step':0,'phase':'initializing'})
                    time.sleep(10)
                while not all(idle(g) for g in owned):time.sleep(5)
                for gpu in owned:
                    claim=ROOT/f'runs/toolbench-sweep/claim{gpu}';(claim/'geometry_full_owner.json').unlink();claim.rmdir()
                owned.clear()
            status('preparing_probes',storage='verified local cache')
            if not (OUT/'probe_plan.json').exists():
                run([PY,'-m','scripts.local.tools.trace_geometry_full_eval','prepare'],OUT/'prepare_cached.log',env())
            if not (OUT/'direction_changes.json').exists():
                status('computing_direction_changes')
                run([PY,'-m','scripts.local.tools.trace_geometry_directions'],OUT/'directions.log',env())
            while not (WAIT/'complete.json').exists() and not (WAIT/'failed.json').exists():
                status('queued_after_4b_single_validation',waiting_for=str(WAIT));time.sleep(10)
            while len(owned)<8:
                for gpu in range(8):
                    if gpu in owned or not idle(gpu):continue
                    claim=ROOT/f'runs/toolbench-sweep/claim{gpu}'
                    try:claim.mkdir()
                    except FileExistsError:continue
                    write(claim/'geometry_full_owner.json',dict(queue=str(OUT),pid=os.getpid(),gpu=gpu));owned.append(gpu)
                if len(owned)<8:status('waiting_for_gpus',owned=owned);time.sleep(5)
            spectra=None
            if not (OUT/'spectra.json').exists():
                spectra=start([PY,'-m','scripts.local.tools.trace_geometry_full_eval','spectra'],OUT/'spectra.log',env('7'));children.append(spectra)
            status('probe_smoke')
            if not (OUT/'probe_smoke.json').exists():
                run([PY,'-m','scripts.local.tools.trace_geometry_full_eval','smoke'],OUT/'smoke.log',env('0'))
            if spectra is not None:assert spectra.wait()==0,'Spectrum extraction failed'
            status('evaluating')
            workers=[start([PY,'-m','scripts.local.tools.trace_geometry_full_eval','worker'],OUT/f'worker{g}.log',env(g)) for g in range(8)]
            children.extend(workers);write(OUT/'workers.json',[dict(gpu=g,pid=p.pid) for g,p in enumerate(workers)])
            while any(p.poll() is None for p in workers):
                assert all(p.poll() in (None,0) for p in workers),'Evaluation worker failed'
                files=list((OUT/'results').glob('*.json'));results=[json.loads(p.read_text()) for p in files]
                status('evaluating',completed=sum(r.get('complete',False) for r in results),total=45,evaluated_conditions=sum(len(r.get('measurements',[])) for r in results))
                time.sleep(15)
            assert all(p.returncode==0 for p in workers)
            status('plotting');run([PY,'-m','scripts.local.tools.trace_geometry_full_eval','report'],OUT/'report.log',env())
            status('completed',figures=str(OUT/'figures'),direction_pairs=24)
        except BaseException:
            status('failed',traceback=traceback.format_exc());raise
        finally:
            for p in children:
                if p.poll() is None:stop(p)
            for gpu in owned:
                c=ROOT/f'runs/toolbench-sweep/claim{gpu}';o=c/'geometry_full_owner.json'
                if idle(gpu) and o.exists() and json.loads(o.read_text())['pid']==os.getpid():o.unlink();c.rmdir()

if __name__=='__main__':main()

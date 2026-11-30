"""Drain paused TRACE children, run one identical judge on each GPU, then resume TRACE."""
from datetime import datetime, timezone
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

import table1_regrade as job

OUT=job.OUT
ROOT=job.ROOT
PY=ROOT/'.venv/bin/python'


def identity(pid):
    try:
        s=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
        return dict(pid=pid,start_ticks=s[19],state=s[0])
    except (FileNotFoundError,ProcessLookupError):return None


def alive(record):
    r=identity(record['pid'])
    return bool(r and r['start_ticks']==record['start_ticks'] and r['state']!='Z')


def health(port):
    try:
        with urllib.request.urlopen(f'http://127.0.0.1:{port}/health',timeout=5) as f:return f.status==200
    except Exception:return False


class AdoptedProcess:
    def __init__(self, record, finished_file=None):
        self.record=record
        self.finished_file=finished_file

    def poll(self):
        if alive(self.record):return None
        return 0 if self.finished_file and self.finished_file.exists() else 1


def free_gpus():
    output=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.used','--format=csv,noheader,nounits'],text=True)
    return {int(s.split(',')[0]) for s in output.splitlines() if float(s.split(',')[1])<500}


def start_server(gpu):
    port=31042+gpu*10
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='4',
             CUDA_HOME='/usr/local/cuda-12.9',TRITON_LIBCUDA_PATH='/usr/local/nvidia/lib64')
    cmd=[str(PY),'-m','sglang.launch_server','--model-path',str(job.MODEL),'--served-model-name','table1-qwen3.8-27b-judge',
         '--host','127.0.0.1','--port',str(port),'--nccl-port',str(32042+gpu*10),'--tp-size','1','--dtype','bfloat16',
         '--mem-fraction-static','0.88','--context-length','65536','--max-total-tokens','524288',
         '--max-running-requests','32','--chunked-prefill-size','8192','--max-prefill-tokens','8192',
         '--disable-cuda-graph','--random-seed','42']
    with (OUT/f'server-gpu{gpu}.log').open('a') as log:
        p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    rec=dict(gpu=gpu,port=port,process=identity(p.pid),command=cmd,started_utc=job.now())
    job.atomic(OUT/f'server-gpu{gpu}.json',rec)
    return p,rec


def start_worker(gpu,port):
    env=dict(os.environ,PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='2')
    cmd=[str(PY),str(ROOT/'scripts/local/math_eval/table1_regrade.py'),'worker','--gpu',str(gpu),'--port',str(port),'--concurrency','32']
    with (OUT/f'worker-gpu{gpu}.log').open('a') as log:
        p=subprocess.Popen(cmd,cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL,start_new_session=True)
    job.atomic(OUT/f'worker-gpu{gpu}.json',dict(gpu=gpu,process=identity(p.pid),command=cmd,started_utc=job.now()))
    return p


def stop_servers(records):
    for rec in records.values():
        if alive(rec['process']):os.killpg(rec['process']['pid'],signal.SIGTERM)


def resume_trace():
    pause=json.loads((OUT/'trace_pause.json').read_text());resumed=[]
    for record in [l['process'] for l in pause['lanes']]+[pause['queue']]:
        if alive(record):
            r=identity(record['pid'])
            if r['state'] in ['T','t']:
                os.kill(record['pid'],signal.SIGCONT);resumed.append(record)
    job.atomic(OUT/'trace_resumed.json',dict(utc=job.now(),resumed=resumed))


def main():
    with (OUT/'supervisor.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (OUT/'supervisor.pid').write_text(str(os.getpid())+'\n')
        assert (OUT/'manifest.json').exists() and (OUT/'protocol.json').exists()
        servers={};records={};workers={};last_summary=0
        for gpu in range(8):
            path=OUT/f'server-gpu{gpu}.json'
            if path.exists():
                record=json.loads(path.read_text())
                if alive(record['process']):
                    records[gpu]=record
                    servers[gpu]=AdoptedProcess(record['process'])
            path=OUT/f'worker-gpu{gpu}.json'
            if gpu in servers and path.exists():
                record=json.loads(path.read_text())
                if alive(record['process']):
                    workers[gpu]=AdoptedProcess(record['process'],OUT/f'worker-gpu{gpu}-finished.json')
        while True:
            free=free_gpus()
            for gpu in range(8):
                if gpu not in servers:
                    if gpu in free:
                        servers[gpu],records[gpu]=start_server(gpu)
                    continue
                if servers[gpu].poll() is not None:
                    raise RuntimeError(f'GPU {gpu} judge server exited; inspect its log. TRACE stays paused.')
                if gpu not in workers and health(records[gpu]['port']):
                    workers[gpu]=start_worker(gpu,records[gpu]['port'])
                if gpu in workers and workers[gpu].poll() not in [None,0]:
                    raise RuntimeError(f'GPU {gpu} judge worker/calibration failed; inspect its log. TRACE stays paused.')
            if not (OUT/'BULK_READY').exists():
                calibrations=[OUT/f'calibration-gpu{g}.json' for g in range(8)]
                passed=[p for p in calibrations if p.exists() and all(r['passed'] for r in json.loads(p.read_text()))]
                if passed:
                    # Each worker independently must pass the identical calibration
                    # before touching jobs; ready GPUs can start while others drain.
                    job.atomic(OUT/'BULK_READY',dict(utc=job.now(),first_calibration=str(passed[0]),each_worker_requires_calibration=True))
            if time.monotonic()-last_summary>30:
                states=job.summarize();last_summary=time.monotonic()
                job.atomic(OUT/'supervisor_status.json',dict(utc=job.now(),phase='judging' if (OUT/'BULK_READY').exists() else 'draining_trace_and_loading_judges',
                    judge_gpus=list(servers),worker_gpus=list(workers),waiting_for_trace_gpus=[g for g in range(8) if g not in servers],states=states))
            if len(workers)==8 and all(p.poll()==0 for p in workers.values()):
                states=job.summarize()
                stop_servers(records)
                # Release judge contexts before any TRACE controller can launch its next child.
                deadline=time.monotonic()+180
                while len(free_gpus())<8 and time.monotonic()<deadline:time.sleep(3)
                if len(free_gpus())<8:raise RuntimeError('Judge GPU memory not released; TRACE kept paused')
                resume_trace()
                job.atomic(OUT/'supervisor_complete.json',dict(utc=job.now(),states=states,all_scored=states.get('done')==113085,trace_resumed=True))
                break
            time.sleep(3)


if __name__=='__main__':
    try:main()
    except Exception as exc:
        job.atomic(OUT/'supervisor_error.json',dict(utc=job.now(),error=repr(exc)))
        raise

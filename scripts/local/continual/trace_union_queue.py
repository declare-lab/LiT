"""Persistent 68-sequence TRACE sweep; claim GPUs after their current RL train+eval completes."""
import argparse
from collections import Counter
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
STATE = ROOT / 'runs/trace-union-4b-8b-9b-base-20261116'
PARENT = ROOT / 'runs/full-9b-output-chunk-recovery-20261116/status.json'
GRID = ['1e-5','3e-5','5e-5','1e-4','2e-4','3e-4','1e-3','2e-3','3e-3','5e-3','1e-2','3e-2']
MODELS = ['base','instruct','qwen3-8b-base','qwen3.5-9b-base']
CODE = ['scripts/local/continual/trace_compact_sequence.py',
        'scripts/local/continual/trace_union_queue.py',
        'scripts/local/continual/sft_speed_preflight.py',
        'scripts/local/continual/cached_sft_rollout.py',
        'scripts/local/continual/sft_round.sh','scripts/local/sft_batch/run_sft.sh',
        'scripts/local/tools/trace_compact_checkpoints.py',
        'scripts/local/continual/generate.py','scripts/local/continual/score_trace.py',
        'scripts/local/continual/raw_sft_rollout.py',
        'slime/backends/megatron_utils/model.py','slime/backends/megatron_utils/adapter_checkpoint.py',
        'slime/utils/arguments.py', 'scripts/models/qwen3-4B.sh','scripts/models/qwen3-8B.sh',
        'scripts/models/qwen3.5-9B.sh']


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, data):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(path)


def name(model, method, lr):
    tag = 'lora-r1' if method=='lora' else 'delta-d0.0005'
    return f'trace-{model}{"" if model=="instruct" else "-raw"}-{tag}-lr{lr}'


def score_complete(run):
    p = ROOT/'runs'/run/'eval/scores.json'
    try:
        s=json.loads(p.read_text())
        return '7' in s['OP'] and len(s['R']['7'])==8
    except (FileNotFoundError,KeyError,ValueError):
        return False


def initialize():
    STATE.mkdir(exist_ok=True)
    pending,existing=[],[]
    for lr in GRID:
        for model in MODELS:
            for method in ['delta','lora']:
                run=name(model,method,lr)
                job={'run':run,'model':model,'method':method,'lr':lr,'rounds':8}
                if score_complete(run):
                    existing.append(job)
                else:
                    if (ROOT/'runs'/run).exists():
                        raise ValueError(f'Unexpected pre-existing incomplete sequence: {run}')
                    pending.append(job)
    assert len(existing)==28 and len(pending)==68,(len(existing),len(pending))
    assert Counter(j['model'] for j in pending)==Counter({'base':10,'instruct':10,'qwen3-8b-base':24,'qwen3.5-9b-base':24})
    hashes={p:hashlib.sha256((ROOT/p).read_bytes()).hexdigest() for p in CODE}
    plan={'created_utc':now(),'grid':GRID,'existing':existing,'jobs':pending,'code_sha256':hashes,
          'protocol':{'rank':1,'lora_alpha':32,'delta_density':0.0005,'precision':'bf16','batch':128,
                      'rounds':8,'fresh_adapter_each_round':True,'save_adapter_only':True,
                      'temporary_hf_max_per_sequence':2,'final_full_checkpoints':0,
                      'speed_preflight':'5 identical BF16 updates original vs cached; fail numerical/speed check => original',
                      'baseline_root_models_retained':True},
          'parent_queue':str(PARENT)}
    if (STATE/'status.json').exists():
        raise ValueError('Queue already initialized; use run to resume')
    write(STATE/'plan.json',plan)
    snapshot=STATE/'code_snapshot';snapshot.mkdir(exist_ok=True)
    for p in CODE:
        dst=snapshot/p;dst.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(ROOT/p,dst)
    state={'created_utc':now(),'pending':pending,'completed':[],'failed':[],'held_families':[],
           'lanes':[{'gpu':g,'lane':40+g,'status':'waiting_parent','job':None} for g in range(8)],
           'status':'waiting_for_current_rl_train_and_eval','existing_completed':28}
    write(STATE/'status.json',state)
    return state


def identity(pid):
    try:
        fields=(Path('/proc')/str(pid)/'stat').read_text().rsplit(')',1)[1].split()
        return {'pid':pid,'start_ticks':fields[19],'state':fields[0]}
    except (FileNotFoundError,ProcessLookupError):
        return None


def alive(p):
    current=identity(p['pid'])
    return bool(current and current['state']!='Z' and current['start_ticks']==p['start_ticks'])


def eligible_gpus(parent):
    # A transient idle GPU between training and math4 evaluation is still reserved.
    allowed=set()
    if parent.get('pending'):
        return allowed
    for lane in parent['lanes']:
        if lane['status']=='idle' and lane.get('run') in parent.get('completed',[]):
            allowed.update(int(g) for g in lane['gpus'].split(','))
    return allowed


def family(job):
    return job['model']+'-'+job['method']


def baseline_ready(model):
    p=ROOT/'runs'/f'trace-{model}{"" if model=="instruct" else "-raw"}-init/eval/scores.json'
    try:return len(json.loads(p.read_text())['R']['-1'])==8
    except (FileNotFoundError,KeyError,ValueError):return False


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['init','run'])
    args=parser.parse_args()
    if args.command=='init':
        s=initialize();print(json.dumps({'pending':len(s['pending']),'existing':28}));return
    with (STATE/'queue.lock').open('w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        (STATE/'queue.pid').write_text(str(os.getpid())+'\n')
        state=json.loads((STATE/'status.json').read_text())
        plan=json.loads((STATE/'plan.json').read_text())
        children={};idle_since={}
        claimroot=ROOT/'runs/toolbench-sweep';claimroot.mkdir(exist_ok=True)
        while True:
            parent=json.loads(PARENT.read_text());allowed=eligible_gpus(parent)
            changed=[p for p,h in plan['code_sha256'].items() if hashlib.sha256((ROOT/p).read_bytes()).hexdigest()!=h]
            stop=(STATE/'STOP').exists()
            for lane in state['lanes']:
                if lane.get('process') and lane['status']=='running':
                    pid=lane['process']['pid']
                    if pid in children:children[pid].poll()
                    if alive(lane['process']):continue
                    job=lane['job'];done=ROOT/'runs'/job['run']/'sequence_complete.json'
                    valid=done.exists() and score_complete(job['run'])
                    if valid:state['completed'].append(job)
                    else:
                        state['failed'].append(dict(job,finished_utc=now(),reason='Sequence exited before verified completion; inspect job log'))
                        if family(job) not in state['held_families']:state['held_families'].append(family(job))
                    claim=claimroot/f'claim{lane["gpu"]}'
                    owner=claim/'trace_union_owner.json'
                    if owner.exists() and json.loads(owner.read_text()).get('run')==job['run']:
                        owner.unlink();claim.rmdir()
                    lane.update(status='idle',job=None,process=None)
                if lane['status']=='running':continue
                if lane['gpu'] not in allowed:
                    lane['status']='waiting_parent';continue
                if stop or changed:
                    lane['status']='stopped' if stop else 'code_changed';continue
                if shutil.disk_usage(ROOT).free < 400 * 2**30:
                    lane['status']='waiting_disk';continue
                result=subprocess.run(['nvidia-smi','-i',str(lane['gpu']),'--query-compute-apps=pid','--format=csv,noheader'],capture_output=True,text=True)
                if result.returncode or result.stdout.strip():
                    lane['status']='waiting_gpu';idle_since.pop(lane['gpu'],None);continue
                idle_since.setdefault(lane['gpu'],time.monotonic())
                if time.monotonic()-idle_since[lane['gpu']]<30:
                    lane['status']='checking_gpu_idle';continue
                active=[x['job'] for x in state['lanes'] if x['status']=='running']
                chosen=None
                for i,j in enumerate(state['pending']):
                    if family(j) in state['held_families']:continue
                    if not baseline_ready(j['model']) and any(x['model']==j['model'] for x in active):continue
                    if not (STATE/'speed_profiles'/f'{family(j)}.json').exists() and any(family(x)==family(j) for x in active):continue
                    chosen=i;break
                if chosen is None:
                    lane['status']='idle';continue
                job=state['pending'][chosen];claim=claimroot/f'claim{lane["gpu"]}'
                try:claim.mkdir()
                except FileExistsError:
                    lane['status']='waiting_claim';continue
                write(claim/'trace_union_owner.json',{'run':job['run'],'queue':str(STATE)})
                env=dict(os.environ,PYTHONPATH=str(ROOT),OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false')
                command=[str(ROOT/'.venv/bin/python'),'scripts/local/continual/trace_compact_sequence.py',job['model'],job['method'],job['lr'],str(lane['gpu']),str(lane['lane']),'--profile-speed']
                with (STATE/f'{job["run"]}.log').open('a') as log:
                    proc=subprocess.Popen(command,cwd=ROOT,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
                children[proc.pid]=proc;state['pending'].pop(chosen)
                lane.update(status='running',job=job,process=identity(proc.pid),started_utc=now())
                write(STATE/'status.json',state)
            state.update(updated_utc=now(),code_changes=changed,parent_eligible_gpus=sorted(allowed),
                         status='stopped' if stop else 'code_changed' if changed else
                         'running' if any(l['status']=='running' for l in state['lanes']) else 'waiting')
            write(STATE/'status.json',state)
            if not state['pending'] and not any(l['status']=='running' for l in state['lanes']):
                state['status']='finished';write(STATE/'status.json',state);break
            if stop and not any(l['status']=='running' for l in state['lanes']):break
            time.sleep(15)


if __name__=='__main__':main()

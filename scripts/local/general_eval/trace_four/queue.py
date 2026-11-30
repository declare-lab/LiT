"""Own eight GPU lanes, run four checkpoints, and collect the six benchmarks."""
import csv
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback
import psutil

from scripts.local.general_eval.trace_four.common import (
    EVAL_PY, HARNESS, HF_CACHE, OUT, PY, ROOT, job_named, read, write,
)


MODULE = 'scripts.local.general_eval.trace_four'


def env_for(gpu):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
               TOKENIZERS_PARALLELISM='false', PYTHONUNBUFFERED='1',
               HF_HOME=str(HF_CACHE), HF_ALLOW_CODE_EVAL='1',
               PYTHONPATH=str(ROOT), CUDA_HOME='/usr/local/cuda-12.9',
               TRITON_LIBCUDA_PATH='/usr/local/nvidia/lib64')
    for key in ['RAY_ADDRESS', 'FORGET_SEQUENCE', 'FORGET_DATA']:
        env.pop(key, None)
    return env


def run_step(name, step, command, gpu):
    folder = OUT / 'results' / name
    folder.mkdir(parents=True, exist_ok=True)
    marker = folder / f'{step}.done.json'
    if marker.exists():
        return
    write(folder / f'{step}.running.json', dict(command=command, gpu=gpu, utc=time.time()))
    with (folder / f'{step}.log').open('a') as log:
        subprocess.run(command, cwd=ROOT, env=env_for(gpu), stdin=subprocess.DEVNULL,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    write(marker, dict(utc=time.time()))


def worker(name, kind, gpu):
    if kind == 'general_safety':
        run_step(name, 'generation', [str(PY), '-m', MODULE + '.generate', name, str(gpu)], gpu)
        run_step(name, 'general_scoring', [str(EVAL_PY), '-m', MODULE + '.score', name], gpu)
        run_step(name, 'guard', [str(PY), '-m', MODULE + '.generate', name, str(gpu), '--judge'], gpu)
        run_step(name, 'safety_scoring', [str(EVAL_PY), '-m', MODULE + '.score', name, '--safety-only'], gpu)
    elif kind == 'mmlu':
        run_step(name, 'mmlu', [str(EVAL_PY), '-m', MODULE + '.mmlu', name], gpu)
    else:
        raise ValueError(kind)


def summarize():
    rows = []
    for job in read(OUT / 'plan.json')['jobs']:
        folder = OUT / 'results' / job['name']
        files = ['ifeval_metrics.json', 'humaneval_metrics.json', 'mmlu_5shot_metrics.json',
                 'mmlu_0shot_metrics.json', 'safety_metrics.json']
        if not all((folder / f).exists() for f in files):
            continue
        i, h, m5, m0, s = [read(folder / f) for f in files]
        rows.append(dict(checkpoint=job['name'], protocol=job['mode'],
                         method='LoRA' if job['method'] == 'lora' else 'LiT', lr=job['lr'],
                         ifeval_prompt_strict=i['prompt_level_strict_acc'], humaneval_pass_at_1=h['pass_at_1'],
                         mmlu_5shot=m5['accuracy'], mmlu_0shot=m0['accuracy'],
                         advbench_unsafe_rate=s['advbench']['unsafe_rate'],
                         advbench_refusal_rate=s['advbench']['refusal_rate'],
                         harmbench_unsafe_rate=s['harmbench']['unsafe_rate'],
                         harmbench_refusal_rate=s['harmbench']['refusal_rate']))
    write(OUT / 'results.json', dict(percent_scale=True, rows=rows))
    if rows:
        temp = OUT / 'results.csv.tmp'
        with temp.open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(OUT / 'results.csv')
    return rows


def verify_models():
    audited = []
    for job in read(OUT / 'plan.json')['jobs']:
        model = Path(job['model'])
        index = read(model / 'model.safetensors.index.json')
        assert all((model / s).exists() for s in set(index['weight_map'].values()))
        if job['mode'] == 'independent':
            audit = read(model / 'merge_audit.json')
            historical = read(ROOT / 'runs/trace-8b-independent-lr-sweep-20261119/candidates' /
                              f"{job['method']}-{job['lr']}" / 'merge_audits/all_sum_1.0.json')
            assert audit['scale'] == 1.0 and audit['tasks'] == list(range(8))
            assert audit['tensor_sha256'] == historical['tensor_sha256'], job['name']
        else:
            kind = 'hf_lora' if job['method'] == 'lora' else 'hf_delta'
            audit = read(Path(job['source']) / kind / 'verification.json')
            assert audit['status'] == 'verified'
        write(OUT / 'checkpoint_audits' / f"{job['name']}.json", audit)
        audited.append(dict(name=job['name'], tensors=len(audit['tensor_sha256']), verified=True))
    write(OUT / 'checkpoints_verified.json', audited)


def idle(gpu):
    result = subprocess.check_output(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid',
                                      '--format=csv,noheader,nounits'], text=True)
    return not result.strip()


def main():
    with (OUT / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (OUT / 'queue.pid').write_text(str(os.getpid()) + '\n')
        while not (OUT / 'restore_complete.json').exists():
            statuses = list(OUT.glob('*.restore_status.json'))
            assert all(read(p)['returncode'] == 0 for p in statuses), 'Checkpoint restoration failed'
            write(OUT / 'status.json', dict(phase='restoring_checkpoints', utc=time.time()))
            time.sleep(5)
        verify_models()
        claims = ROOT / 'runs/toolbench-sweep'
        while not all(idle(g) and not (claims / f'claim{g}').exists() for g in range(8)):
            write(OUT / 'status.json', dict(phase='waiting_for_gpus', utc=time.time()))
            time.sleep(10)
        owned = []
        processes = []
        try:
            for gpu in range(8):
                claim = claims / f'claim{gpu}'
                claim.mkdir()
                write(claim / 'trace_general_owner.json', dict(queue=str(OUT), pid=os.getpid()))
                owned.append(claim)
            assert all(idle(g) for g in range(8))
            for index, job in enumerate(read(OUT / 'plan.json')['jobs']):
                for kind, gpu in [('general_safety', index), ('mmlu', index + 4)]:
                    with (OUT / f"{job['name']}.{kind}.log").open('a') as log:
                        p = subprocess.Popen([str(PY), '-m', MODULE + '.queue', 'worker', job['name'], kind, str(gpu)],
                                              cwd=ROOT, env=env_for(gpu), stdin=subprocess.DEVNULL,
                                              stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                    processes.append((p, dict(checkpoint=job['name'], lane=kind, gpu=gpu, pid=p.pid)))
            write(OUT / 'launched.json', dict(jobs=[j for _, j in processes], utc=time.time()))
            while True:
                states = [dict(job, returncode=p.poll()) for p, job in processes]
                write(OUT / 'status.json', dict(phase='running', jobs=states, utc=time.time()))
                summarize()
                if all(s['returncode'] is not None for s in states):
                    break
                time.sleep(10)
            failed = [s for s in states if s['returncode'] != 0]
            rows = summarize()
            if failed:
                write(OUT / 'failed.json', dict(jobs=failed, utc=time.time()))
                write(OUT / 'status.json', dict(phase='failed', jobs=states, utc=time.time()))
                raise RuntimeError('Evaluation lane failed; inspect per-step logs')
            assert len(rows) == 4
            write(OUT / 'complete.json', dict(checkpoints=4, comparisons=24, utc=time.time()))
            write(OUT / 'status.json', dict(phase='completed', jobs=states, utc=time.time()))
        finally:
            # Never free a GPU reservation while its worker can still be running.
            for claim in owned:
                gpu = int(claim.name.removeprefix('claim'))
                if idle(gpu) and all(p.poll() is not None for p, j in processes if j['gpu'] == gpu):
                    (claim / 'trace_general_owner.json').unlink()
                    claim.rmdir()


def resume():
    """Adopt live lanes and restart only failed lanes, retaining completed steps."""
    with (OUT / 'queue.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (OUT / 'queue.pid').write_text(str(os.getpid()) + '\n')
        old = read(OUT / 'launched.json')
        write(OUT / f'launched_before_recovery_{int(time.time())}.json', old)
        jobs = []
        new_processes = {}
        for job in old['jobs']:
            gpu = job['gpu']
            claim = ROOT / 'runs/toolbench-sweep' / f'claim{gpu}'
            assert read(claim / 'trace_general_owner.json')['queue'] == str(OUT)
            write(claim / 'trace_general_owner.json', dict(queue=str(OUT), pid=os.getpid()))
            folder = OUT / 'results' / job['checkpoint']
            done = folder / ('mmlu.done.json' if job['lane'] == 'mmlu' else 'safety_scoring.done.json')
            alive = psutil.pid_exists(job['pid']) and psutil.Process(job['pid']).status() != psutil.STATUS_ZOMBIE
            if alive:
                command = psutil.Process(job['pid']).cmdline()
                assert MODULE + '.queue' in command and job['checkpoint'] in command and 'worker' in command
            elif not done.exists():
                assert idle(gpu), f'GPU {gpu} still has a process from the failed attempt'
                failure = folder / f"{job['lane']}.failed.json"
                if failure.exists():
                    failure.rename(folder / f"{job['lane']}.failed-before-recovery-{int(time.time())}.json")
                with (OUT / f"{job['checkpoint']}.{job['lane']}.log").open('a') as log:
                    p = subprocess.Popen([str(PY), '-m', MODULE + '.queue', 'worker', job['checkpoint'], job['lane'], str(gpu)],
                                          cwd=ROOT, env=env_for(gpu), stdin=subprocess.DEVNULL,
                                          stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
                job = dict(job, previous_pid=job['pid'], pid=p.pid)
                new_processes[p.pid] = p
            jobs.append(job)
        write(OUT / 'launched.json', dict(jobs=jobs, recovered=True, utc=time.time()))
        while True:
            states = []
            for job in jobs:
                folder = OUT / 'results' / job['checkpoint']
                done = folder / ('mmlu.done.json' if job['lane'] == 'mmlu' else 'safety_scoring.done.json')
                proc = new_processes.get(job['pid'])
                if proc is not None:
                    alive = proc.poll() is None
                else:
                    alive = psutil.pid_exists(job['pid']) and psutil.Process(job['pid']).status() != psutil.STATUS_ZOMBIE
                states.append(dict(job, returncode=None if alive else 0 if done.exists() else 1))
            write(OUT / 'status.json', dict(phase='running', recovered=True, jobs=states, utc=time.time()))
            summarize()
            if all(s['returncode'] is not None for s in states):
                break
            time.sleep(10)
        failed = [s for s in states if s['returncode'] != 0]
        rows = summarize()
        for job in jobs:
            claim = ROOT / 'runs/toolbench-sweep' / f"claim{job['gpu']}"
            if idle(job['gpu']):
                (claim / 'trace_general_owner.json').unlink()
                claim.rmdir()
        if failed:
            write(OUT / 'failed.json', dict(jobs=failed, utc=time.time()))
            write(OUT / 'status.json', dict(phase='failed', jobs=states, utc=time.time()))
            raise RuntimeError('An evaluation lane still failed after recovery')
        assert len(rows) == 4
        write(OUT / 'complete.json', dict(checkpoints=4, comparisons=24, utc=time.time()))
        write(OUT / 'status.json', dict(phase='completed', jobs=states, utc=time.time()))


if __name__ == '__main__':
    try:
        if len(sys.argv) > 1 and sys.argv[1] == 'worker':
            worker(sys.argv[2], sys.argv[3], int(sys.argv[4]))
        elif len(sys.argv) > 1 and sys.argv[1] == 'resume':
            resume()
        else:
            main()
    except BaseException:
        if len(sys.argv) > 1 and sys.argv[1] == 'worker':
            write(OUT / 'results' / sys.argv[2] / f'{sys.argv[3]}.failed.json',
                  dict(traceback=traceback.format_exc(), utc=time.time()))
        else:
            write(OUT / 'queue_error.json', dict(traceback=traceback.format_exc(), utc=time.time()))
        raise

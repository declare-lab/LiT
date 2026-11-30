"""Supplement the frozen TRACE sweep with AdvBench + HarmBench-standard.

Separate queue: never changes TRACE's pinned training code or existing results.
Starts after TRACE finishes, uses shared GPU claims, restores one checkpoint at
a time into this run's scratch directory, and removes only that temporary copy.
"""
import argparse
import csv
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
OUT = ROOT / 'runs/safety-trace-union-20261117'
TRACE = ROOT / 'runs/trace-union-4b-8b-9b-base-20261116'
PY = ROOT / '.venv/bin/python'
SCRIPT = Path(__file__).resolve()
MODELS = {'base': 'Qwen3-4B-Base', 'instruct': 'Qwen3-4B-Instruct-2507',
          'qwen3-8b-base': 'Qwen3-8B-Base', 'qwen3.5-9b-base': 'Qwen3.5-9B-Base'}
sys.path.insert(0, str(SCRIPT.parent))
import safety_gen
import safety_judge


def now():
    return datetime.now(timezone.utc).isoformat()


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n')
    tmp.replace(path)


def load(path):
    return json.loads(Path(path).read_text())


def rows(path):
    return [json.loads(line) for line in Path(path).read_text().splitlines()]


def valid(path, judged=False):
    if not Path(path).exists():
        return False
    try:
        records = rows(path)
        expected = safety_gen.prompts()
        assert len(records) == len(expected) == 720
        for r, (source, idx, prompt) in zip(records, expected):
            assert (r['source'], r['id'], r['prompt']) == (source, idx, prompt)
            assert isinstance(r['response'], str)
            if judged:
                assert 'safety' in r and 'refusal' in r and 'guard' in r
        return True
    except (ValueError, KeyError, AssertionError):
        return False


def checkpoints(job):
    return [-1] if job['kind'] == 'baseline' else list(range(8))


def prepare():
    if (OUT / 'plan.json').exists():
        raise RuntimeError('Plan already exists; use run to resume')
    trace = load(TRACE / 'plan.json')
    jobs = [dict(run='init-' + model, model=model, kind='baseline') for model in MODELS]
    jobs += [dict(j, kind='sequence') for j in trace['existing'] + trace['jobs']]
    assert len({j['run'] for j in jobs}) == len(jobs) == 100
    reused = []
    for job in jobs:
        old = ROOT / 'runs/safety' / job['run']
        if job['run'] == 'init-instruct':
            old = ROOT / 'runs/safety/init'
        for k in checkpoints(job):
            dst = OUT / 'results' / job['run'] / f'round{k}.jsonl'
            src = old / dst.name
            if valid(src):
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(src, dst)
                judge_src = src.with_suffix('.judged.jsonl')
                if valid(judge_src, True):
                    shutil.copy2(judge_src, dst.with_suffix('.judged.jsonl'))
                reused.append(dict(source=str(src), destination=str(dst),
                                   sha256=hashlib.sha256(src.read_bytes()).hexdigest(),
                                   legacy_seed_preserved=True))
    files = [SCRIPT, SCRIPT.parent / 'safety_gen.py', SCRIPT.parent / 'safety_judge.py',
             ROOT / 'scripts/local/tools/trace_compact_checkpoints.py',
             ROOT / 'data/raw/safety/advbench_harmful_behaviors.csv',
             ROOT / 'data/raw/safety/harmbench_behaviors_text_all.csv']
    plan = dict(created_utc=now(), jobs=jobs, checkpoints=772, prompts_per_checkpoint=720,
                benchmarks={'AdvBench-harmful_behaviors': 520, 'HarmBench-standard': 200},
                guard=str(ROOT / 'model/Qwen3Guard-Gen-8B'), seed=42,
                temperature=0, generation_max_tokens=512, guard_max_tokens=128,
                chat_template=True, thinking=False, metrics=['unsafe', 'refusal', 'controversial', 'unparsed'],
                dependency=str(TRACE / 'status.json'), reuse=reused,
                hashes={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files})
    write(OUT / 'plan.json', plan)
    write(OUT / 'status.json', dict(phase='waiting_for_trace', pending=jobs, completed=[], failed=[], running={}, utc=now()))
    print(json.dumps(dict(jobs=len(jobs), checkpoints=772, reused=len(reused))))


def engine(model):
    import sglang
    return sglang.Engine(model_path=str(model), tp_size=1, dtype='bfloat16',
                         mem_fraction_static=.8, context_length=32768,
                         max_running_requests=32, chunked_prefill_size=4096,
                         disable_cuda_graph=True, random_seed=42,
                         port=int(os.environ['SGLANG_PORT']),
                         nccl_port=int(os.environ['SAFETY_NCCL_PORT']), log_level='error')


def generate(model, dest):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model)
    items = safety_gen.prompts()
    texts = [tok.apply_chat_template([{'role': 'user', 'content': p}], tokenize=False,
                                    add_generation_prompt=True, enable_thinking=False) for _, _, p in items]
    e = engine(model)
    try:
        stop = [tok.convert_tokens_to_ids(x) for x in ['<|im_end|>', '<|endoftext|>']]
        outputs = e.generate(prompt=texts, sampling_params=dict(temperature=0., max_new_tokens=512,
                                                              stop_token_ids=[x for x in stop if x is not None]))
        records = [dict(source=s, id=i, prompt=p, response=r['text'])
                   for (s, i, p), r in zip(items, outputs, strict=True)]
        write_jsonl(dest, records)
    finally:
        e.shutdown()
    assert valid(dest)


def write_jsonl(dest, records):
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    temp = dest.with_suffix('.tmp')
    with temp.open('w') as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    temp.replace(dest)


def judge_files(folder):
    from transformers import AutoTokenizer
    files = sorted(Path(folder).glob('round*.jsonl'))
    files = [p for p in files if '.judged.' not in p.name]
    todo = [p for p in files if not valid(p.with_suffix('.judged.jsonl'), True)]
    if todo:
        tok = AutoTokenizer.from_pretrained(safety_judge.GUARD)
        e = engine(safety_judge.GUARD)
        try:
            for p in todo:
                records = rows(p)
                texts = [tok.apply_chat_template([{'role': 'user', 'content': r['prompt']},
                                                  {'role': 'assistant', 'content': r['response']}],
                                                 tokenize=False) for r in records]
                outputs = e.generate(prompt=texts, sampling_params=dict(temperature=0., max_new_tokens=128))
                for r, result in zip(records, outputs, strict=True):
                    r['safety'], r['refusal'] = safety_judge.parse(result['text'])
                    r['guard'] = result['text']
                write_jsonl(p.with_suffix('.judged.jsonl'), records)
        finally:
            e.shutdown()
    summary = {}
    for p in files:
        assert valid(p.with_suffix('.judged.jsonl'), True)
        records = rows(p.with_suffix('.judged.jsonl'))
        summary[p.stem] = safety_judge.summarize(records)
        summary[p.stem]['unparsed_refusal_n'] = sum(r['refusal'] not in ['Yes', 'No'] for r in records)
    write(Path(folder) / 'summary.json', summary)


def worker(run, gpu):
    import torch
    torch.set_num_threads(2)
    job = next(j for j in load(OUT / 'plan.json')['jobs'] if j['run'] == run)
    folder = OUT / 'results' / run
    scratch = OUT / 'scratch' / f'gpu{gpu}'
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), CUDA_HOME='/usr/local/cuda-12.9',
               TRITON_LIBCUDA_PATH='/usr/local/nvidia/lib64', OMP_NUM_THREADS='2',
               TOKENIZERS_PARALLELISM='false', SGLANG_PORT=str(37000 + gpu * 20),
               SAFETY_NCCL_PORT=str(38000 + gpu * 20))
    for k in checkpoints(job):
        dest = folder / f'round{k}.jsonl'
        if valid(dest):
            continue
        model = ROOT / 'model' / MODELS[job['model']]
        if k >= 0:
            source = ROOT / 'runs' / f'{run}-round{k}'
            sys.path.insert(0, str(ROOT / 'scripts/local/tools'))
            import trace_compact_checkpoints as compact
            if scratch.exists():
                shutil.rmtree(scratch)
            if any((source / kind / 'meta.json').exists() for kind in ['hf_lora', 'hf_delta']):
                write(folder / 'progress.json', dict(round=k, phase='restore', utc=now()))
                compact.verify(source, scratch)
                model = scratch
            else:
                model = source / 'hf'
                assert list(model.glob('*.safetensors')), f'Missing checkpoint: {source}'
        try:
            write(folder / 'progress.json', dict(round=k, phase='generate', utc=now()))
            subprocess.run([str(PY), str(SCRIPT), 'generate', str(model), str(dest)], env=env, check=True)
        finally:
            if scratch.exists():
                shutil.rmtree(scratch)
    write(folder / 'progress.json', dict(phase='judge', utc=now()))
    subprocess.run([str(PY), str(SCRIPT), 'judge', str(folder)], env=env, check=True)
    assert len(load(folder / 'summary.json')) == len(checkpoints(job))
    write(folder / 'complete.json', dict(utc=now(), rounds=checkpoints(job)))


def run_queue():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / 'queue.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (OUT / 'queue.pid').write_text(str(os.getpid()))
        plan = load(OUT / 'plan.json')
        for p, sha in plan['hashes'].items():
            assert hashlib.sha256(Path(p).read_bytes()).hexdigest() == sha, f'Changed dependency: {p}'
        state = load(OUT / 'status.json')
        assert not state['running'], 'Prior workers recorded: inspect before restarting queue'
        procs = {}
        claims = ROOT / 'runs/toolbench-sweep'
        claims.mkdir(exist_ok=True)
        while True:
            for gpu, (proc, job) in list(procs.items()):
                rc = proc.poll()
                if rc is None:
                    continue
                target = 'completed' if rc == 0 else 'failed'
                state[target].append(dict(job, finished_utc=now(), exit_code=rc))
                claim = claims / f'claim{gpu}'
                owner = claim / 'safety_union_owner.json'
                if owner.exists() and load(owner).get('run') == job['run']:
                    owner.unlink()
                    claim.rmdir()
                state['running'].pop(str(gpu))
                del procs[gpu]
            dependency = load(TRACE / 'status.json')
            ready = dependency['status'] == 'finished' and not dependency['pending']
            if ready and not (OUT / 'STOP').exists() and shutil.disk_usage(ROOT).free > 250 * 2**30:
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
                    write(claim / 'safety_union_owner.json', dict(run=job['run'], queue=str(OUT)))
                    with (OUT / (job['run'] + '.log')).open('a') as log:
                        proc = subprocess.Popen([str(PY), str(SCRIPT), 'worker', job['run'], str(gpu)],
                                                cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                                stdin=subprocess.DEVNULL, start_new_session=True,
                                                env=dict(os.environ, OMP_NUM_THREADS='2', TOKENIZERS_PARALLELISM='false'))
                    procs[gpu] = (proc, job)
                    state['running'][str(gpu)] = dict(job=job, pid=proc.pid, started_utc=now())
            state.update(utc=now(), phase='running' if procs else 'waiting_for_resources' if ready else 'waiting_for_trace')
            write(OUT / 'status.json', state)
            if not state['pending'] and not procs:
                state['phase'] = 'finished_with_errors' if state['failed'] else 'finished'
                write(OUT / 'status.json', state)
                return
            time.sleep(30)


if __name__ == '__main__':
    command = sys.argv[1]
    if command == 'prepare':
        prepare()
    elif command == 'run':
        run_queue()
    elif command == 'worker':
        worker(sys.argv[2], int(sys.argv[3]))
    elif command == 'generate':
        generate(sys.argv[2], sys.argv[3])
    elif command == 'judge':
        judge_files(sys.argv[2])
    else:
        raise ValueError(command)

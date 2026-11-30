"""Queue all 21 Table 1 rows after TRACE, removing only the empty think suffix.

One original Slime evaluation pipeline per GPU. All six datasets are regenerated
using the final checkpoint; no merged model copies, optimizer or training.
"""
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
SCRIPT = Path(__file__).resolve()
OUT = ROOT / 'runs/table1-no-empty-think-t1-20261117'
TRACE = ROOT / 'runs/trace-union-4b-8b-9b-base-20261116/status.json'
SAFETY = ROOT / 'runs/safety-trace-union-20261117'
OLD = ROOT / 'runs/table1-unified-regrade-20261117/manifest.json'
PY = ROOT / '.venv/bin/python'
LAUNCH = SCRIPT.with_name('table1_no_think_launch.sh')
TASKS = ['math500', 'aime2025', 'amc23', 'minerva_math', 'olympiadbench', 'college_math']
COUNTS = [500, 480, 640, 272, 675, 2818]
MODELS = {'4B': 'Qwen3-4B-Base', '8B': 'Qwen3-8B-Base', '9B': 'Qwen3.5-9B-Base'}
CONFIGS = {'4B': 'qwen3-4B', '8B': 'qwen3-8B', '9B': 'qwen3.5-9B'}
SUFFIX = '<think>\n\n</think>\n\n'


def now():
    return datetime.now(timezone.utc).isoformat()


def load(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f'.{os.getpid()}.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n')
    temp.replace(path)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def prepare():
    assert not (OUT / 'plan.json').exists(), 'Already prepared: use run'
    old = load(OLD)
    jobs, hashes = [], {}
    for g in old['groups']:
        key = g['model'] + '-' + g['method']
        job = dict(g, key=key, datasets=[], original_sources=[], base=str(ROOT / 'model' / MODELS[g['model']]))
        base = g['method'] == 'Vanilla'
        checkpoint = Path(job['base']) if base else ROOT / 'runs' / g['runs'][0] / 'checkpoints'
        job['checkpoint'] = str(checkpoint)
        if not base:
            assert (checkpoint / 'latest_checkpointed_iteration.txt').read_text().strip() == '99'
            iteration = checkpoint / 'iter_0000099'
            assert list(iteration.glob('*.distcp')) and (iteration / '.metadata').exists()
            job['checkpoint_files'] = [dict(path=str(p), size=p.stat().st_size, mtime_ns=p.stat().st_mtime_ns)
                                       for p in iteration.rglob('*') if p.is_file()]
            for name in ['.metadata', 'common.pt', 'slime_lora.json', 'slime_delta_rl.json']:
                if (iteration / name).exists(): hashes[str(iteration / name)] = sha(iteration / name)
        for ti, task in enumerate(TASKS):
            sources = [s for s in old['sources'] if s['path'].endswith('-' + task + '.jsonl')
                       and any('/' + r + '/' in s['path'] for r in g['runs'])]
            assert len(sources) == 1, (key, task, sources)
            source = sources[0]
            job['original_sources'].append(source)
            assert sha(source['path']) == source['sha256']
            records = [json.loads(line) for line in open(source['path'])]
            assert len(records) == COUNTS[ti]
            prompts = {}
            repetitions = {}
            for r in records:
                p = r['prompt']
                assert p.endswith(SUFFIX), (key, task, repr(p[-100:]))
                clean = p[:-len(SUFFIX)]
                assert clean.endswith('<|im_start|>assistant\n')
                assert SUFFIX not in clean
                item = dict(prompt=clean, label=r['label'])
                idx = r['problem_index']
                if idx in prompts: assert prompts[idx] == item
                prompts[idx] = item
                repetitions[idx] = repetitions.get(idx, 0) + 1
            n = 16 if task in ['aime2025', 'amc23'] else 1
            assert set(repetitions.values()) == {n}
            assert sorted(prompts) == list(range(len(prompts)))
            dest = OUT / 'inputs' / key / (task + '.jsonl')
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_text(''.join(json.dumps(prompts[i], ensure_ascii=False) + '\n' for i in sorted(prompts)))
            hashes[str(dest)] = sha(dest)
            job['datasets'].append(dict(name=task, path=str(dest), n_samples_per_eval_prompt=n,
                                        max_response_len=16384, stop_token_ids=[248046, 248044] if g['model'] == '9B' else [151645]))
        cfg = OUT / 'configs' / (key + '.json')
        # JSON is valid YAML and accepted by the existing eval config loader.
        write(cfg, dict(eval=dict(defaults=dict(input_key='prompt', label_key='label',
            apply_chat_template=False, apply_chat_template_kwargs={}, rm_type='math',
            temperature=1.0, top_p=.95, top_k=-1), datasets=job['datasets'])))
        job['config'] = str(cfg)
        hashes[str(cfg)] = sha(cfg)
        jobs.append(job)
    # Match precisely the original inputs/references for each method within scale.
    for model in MODELS:
        groups = [j for j in jobs if j['model'] == model]
        for ti in range(6):
            assert len({hashes[j['datasets'][ti]['path']] for j in groups}) == 1
    deps = [SCRIPT, LAUNCH, SCRIPT.with_name('table1_no_think_eval.py'), SCRIPT.with_name('table1_no_think_rollout.py'),
            ROOT / 'scripts/local/run_qwen3_4b_default.sh', ROOT / 'scripts/local/metrics.py',
            ROOT / 'slime/rollout/rm_hub/math_utils.py', ROOT / 'slime/rollout/sglang_rollout.py',
            ROOT / 'slime/backends/megatron_utils/model.py', ROOT / 'slime/backends/megatron_utils/checkpoint.py']
    hashes.update({str(p): sha(p) for p in deps})
    plan = dict(created_utc=now(), jobs=jobs, hashes=hashes, dependency=str(TRACE),
                samples=113085, benchmark_groups=126, seed=42,
                protocol=dict(change='remove exact terminal empty-think block only',
                              temperature=1., top_p=.95, top_k=-1, max_response_len=16384,
                              precision='bfloat16', grader='slime rm_type=math (grade_answer_verl)',
                              model_loading='original Slime checkpoint/native adapter path',
                              num_rollout=0, optimizer=False, gpu_per_job=1,
                              avg='unweighted mean of six benchmark mean accuracies; not pass@16',
                              historical_coordinate_seeds='restore original checkpoint coordinates, no reselection',
                              note='TP1 serving; batching/parallelism differ from old jobs; fixed seed is not bitwise matching'))
    write(OUT / 'plan.json', plan)
    write(OUT / 'status.json', dict(phase='waiting_for_trace', pending=jobs, running={}, completed=[], failed=[], utc=now()))
    print('Prepared 21 rows, 126 groups, 113085 fresh responses; all prompt/reference checks passed.', flush=True)


def command(job, gpu, attempt, validate=False):
    dest = OUT / 'results' / job['key'] / f'attempt{attempt}'
    dest.mkdir(parents=True, exist_ok=True)
    extra = ['--seed', '42', '--rollout-seed', '42', '--lora-init-seed', '42',
             '--eval-function-path', 'scripts.local.math_eval.table1_no_think_rollout.generate_rollout',
             '--sglang-max-running-requests', '64', '--sglang-server-concurrency', '64',
             '--sglang-chunked-prefill-size', '4096', '--sglang-context-length', '32768',
             '--delta-rl-output-chunk-size', '1024', '--rollout-stop-token-ids']
    extra += ['248046', '248044'] if job['model'] == '9B' else ['151645']
    env = dict(os.environ, MODEL_CFG=CONFIGS[job['model']], MODEL_DIR=job['base'],
               HF_CHECKPOINT=job['base'], PRECISION='bf16', NUM_GPUS='1', NUM_ROLLOUT='0',
               OFFLOAD_TRAIN='1', ROLLOUT_GPUS_PER_ENGINE='1', ROLLOUT_BATCH_SIZE='32',
               ROLLOUT_TEMPERATURE='1.0', SGLANG_MEM_FRACTION='.8',
               CUDA_VISIBLE_DEVICES=str(gpu), RAY_ADDRESS='local',
               RAY_TMPDIR=f'/tmp/table1nt-gpu{gpu}-{job["key"]}-a{attempt}',
               SLIME_SGLANG_PORT_BASE=str(40000 + gpu * 500),
               SLIME_TRAIN_PORT_BASE=str(45000 + gpu * 500), WANDB_MODE='disabled',
               SLIME_RUN_DIR=str(dest), SLIME_EVAL_RESPONSE_LIMIT='16384',
               EVAL_CONFIG=job['config'], RUN_NAME='table1-no-think-' + job['key'],
               SLIME_EVAL_BASE='1' if job['method'] == 'Vanilla' else '0',
               SLIME_EVAL_BASE_LORA='0', PYTHONUNBUFFERED='1',
               TABLE1_VALIDATE_ONLY='1' if validate else '0')
    if 'LoRA' in job['method']:
        env.update(MODE='lora', LORA_RANK='16', LORA_ALPHA='32', LORA_ROLLOUT='adapter')
    elif 'LightLearning' in job['method']:
        density = {'4B': '0.009090909090909092', '8B': '0.006283967391304348', '9B': '0.006255446726280691'}
        env.update(MODE='delta', DENSITY=density[job['model']], DELTA_EXECUTION='adapter', SELECTION='random')
        extra += ['--delta-rl-random-seed', '1']  # Metadata validation; restore existing coordinates.
    else:
        env.update(MODE='full')
    # GRPO/DAPO change training only; inference and math RM use the same path.
    env.update(ALGO='grpo', EXTRA_ARGS=' '.join(extra))
    cmd = ['bash', str(LAUNCH), '--load', job['checkpoint'], '--no-load-optim', '--no-load-rng']
    write(dest / 'launch.json', dict(command=cmd, env={k: v for k, v in env.items()
          if k not in os.environ or os.environ[k] != v}, utc=now()))
    return cmd, env, dest


def verify_result(job, dest):
    assert (dest / 'evaluation_finished.json').exists()
    manifest = load(dest / 'loaded_checkpoint.json')
    assert manifest['additional_training_updates'] == 0 and manifest['optimizer_created'] is False
    summary = []
    for ti, task in enumerate(TASKS):
        files = list((dest / 'eval').glob('step-*-' + task + '.jsonl'))
        assert len(files) == 1
        rows = [json.loads(line) for line in files[0].open()]
        inputs = [json.loads(line) for line in open(job['datasets'][ti]['path'])]
        assert len(rows) == COUNTS[ti]
        n = job['datasets'][ti]['n_samples_per_eval_prompt']
        assert sorted(r['index'] for r in rows) == list(range(len(rows)))
        for r in rows:
            assert (r['prompt'], r['label']) == (inputs[r['index'] // n]['prompt'], inputs[r['index'] // n]['label'])
            assert r['reward'] in (0, 1) and r['status'] in ('COMPLETED', 'TRUNCATED')
        score = sum(r['reward'] for r in rows) / len(rows) * 100
        summary.append(dict(task=task, n=len(rows), accuracy=score, old_accuracy=job['expected'][ti],
                            change_pp=score-job['expected'][ti],
                            mean_tokens=sum(r['response_length'] for r in rows)/len(rows),
                            truncated=sum(r['status']=='TRUNCATED' for r in rows),
                            file=str(files[0]), sha256=sha(files[0])))
    result = dict(key=job['key'], model=job['model'], method=job['method'], utc=now(),
                  avg=sum(r['accuracy'] for r in summary)/6, tasks=summary)
    write(dest.parent / 'complete.json', result)
    return result


def worker(key, gpu, attempt, validate=False):
    import psutil
    job = next(j for j in load(OUT / 'plan.json')['jobs'] if j['key'] == key)
    complete = OUT / 'results' / key / 'complete.json'
    if not validate and complete.exists():
        previous = load(complete)
        previous_dir = Path(previous['tasks'][0]['file']).parent.parent
        verify_result(job, previous_dir)
        print('Reusing verified completed evaluation:', key, flush=True)
        return
    for rec in job.get('checkpoint_files', []):
        stat = Path(rec['path']).stat()
        assert stat.st_size == rec['size'] and stat.st_mtime_ns == rec['mtime_ns'], rec['path']
    cmd, env, dest = command(job, gpu, attempt, validate)
    children = {}
    with (dest / 'eval.log').open('a') as log:
        p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT,
                             stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            parent = psutil.Process(p.pid)
            while p.poll() is None:
                try:
                    for child in parent.children(recursive=True):
                        children[child.pid] = child.create_time()
                except psutil.NoSuchProcess:
                    pass
                time.sleep(2)
            assert p.returncode == 0, f'Evaluation exit={p.returncode}; see {dest}/eval.log'
        finally:
            # Only this job's known descendants (PID plus creation time), never ray stop globally.
            owned = []
            for pid, created in children.items():
                try:
                    child = psutil.Process(pid)
                    if child.create_time() == created:
                        child.terminate(); owned.append(child)
                except psutil.NoSuchProcess:
                    pass
            _, alive = psutil.wait_procs(owned, timeout=15)
            for child in alive:
                try: child.kill()
                except psutil.NoSuchProcess: pass
    if not validate:
        verify_result(job, dest)


def summarize():
    records = [load(p) for p in (OUT / 'results').glob('*/complete.json')]
    header = ['model', 'method'] + TASKS + ['Avg.']
    with (OUT / 'scores.csv').open('w') as f:
        w = csv.writer(f); w.writerow(header)
        for j in load(OUT / 'plan.json')['jobs']:
            r = next((r for r in records if r['key'] == j['key']), None)
            if r: w.writerow([r['model'], r['method']] + [x['accuracy'] for x in r['tasks']] + [r['avg']])
    write(OUT / 'comparison.json', records)


def hold_safety():
    marker = SAFETY / 'STOP'
    token = 'Waiting for ' + str(OUT) + '\n'
    if marker.exists():
        assert marker.read_text() == token, 'Safety already held by another task'
    else:
        marker.write_text(token)
    write(OUT / 'safety_hold.json', dict(path=str(marker), token=token))


def release_safety():
    rec = load(OUT / 'safety_hold.json')
    p = Path(rec['path'])
    if p.exists() and p.read_text() == rec['token']: p.unlink()
    write(OUT / 'safety_released.json', dict(utc=now()))


def run_queue():
    with (OUT / 'queue.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        (OUT / 'queue.pid').write_text(str(os.getpid()))
        plan = load(OUT / 'plan.json')
        for path, expected in plan['hashes'].items():
            assert sha(path) == expected, f'Changed dependency: {path}'
        state = load(OUT / 'status.json')
        assert not state['running'], 'Inspect prior workers before restarting'
        checks = load(OUT / 'preflight.json')
        assert len(checks) == 21 and all(r['exit_code'] == 0 for r in checks), 'Preflight incomplete'
        inputs = load(OUT / 'dataset_preflight.json')
        assert len(inputs) == 18 and all(r['passed'] for r in inputs), 'Dataset preflight incomplete'
        hold_safety()
        procs = {}
        claims = ROOT / 'runs/toolbench-sweep'
        claims.mkdir(exist_ok=True)
        while True:
            for gpu, (p, job, attempt) in list(procs.items()):
                rc = p.poll()
                if rc is None: continue
                complete = OUT / 'results' / job['key'] / 'complete.json'
                if rc == 0 and complete.exists():
                    state['completed'].append(dict(key=job['key'], utc=now()))
                elif attempt < 2:
                    state.setdefault('retries', []).append(dict(key=job['key'], attempt=attempt, exit_code=rc))
                    state['pending'].append(dict(job, attempt=attempt + 1))
                else:
                    state['failed'].append(dict(key=job['key'], exit_code=rc, utc=now()))
                claim = claims / f'claim{gpu}'
                owner = claim / 'table1_no_think_owner.json'
                if owner.exists() and load(owner)['key'] == job['key']:
                    owner.unlink(); claim.rmdir()
                state['running'].pop(str(gpu)); del procs[gpu]
                summarize()
            dep = load(TRACE)
            ready = dep['status'] == 'finished' and not dep['pending']
            if ready and not (OUT / 'STOP').exists() and shutil.disk_usage(ROOT).free > 100 * 2**30:
                for gpu in range(8):
                    if gpu in procs or not state['pending']: continue
                    free = subprocess.run(['nvidia-smi', '-i', str(gpu), '--query-compute-apps=pid',
                                           '--format=csv,noheader'], capture_output=True, text=True)
                    if free.returncode or free.stdout.strip(): continue
                    claim = claims / f'claim{gpu}'
                    try: claim.mkdir()
                    except FileExistsError: continue
                    job = state['pending'].pop(0); attempt = job.get('attempt', 1)
                    write(claim / 'table1_no_think_owner.json', dict(key=job['key'], queue=str(OUT)))
                    with (OUT / (job['key'] + '.log')).open('a') as log:
                        p = subprocess.Popen([str(PY), str(SCRIPT), 'worker', job['key'], str(gpu), str(attempt)],
                                             cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                             stdin=subprocess.DEVNULL, start_new_session=True)
                    procs[gpu] = (p, job, attempt)
                    state['running'][str(gpu)] = dict(key=job['key'], pid=p.pid, attempt=attempt, started_utc=now())
            state.update(utc=now(), phase='running' if procs else 'waiting_for_resources' if ready else 'waiting_for_trace')
            write(OUT / 'status.json', state)
            if not state['pending'] and not procs:
                state.update(phase='finished_with_errors' if state['failed'] else 'finished', utc=now())
                write(OUT / 'status.json', state)
                summarize(); release_safety()
                return
            time.sleep(30)


if __name__ == '__main__':
    cmd = sys.argv[1]
    if cmd == 'prepare': prepare()
    elif cmd == 'run': run_queue()
    elif cmd == 'worker': worker(sys.argv[2], int(sys.argv[3]), int(sys.argv[4]))
    elif cmd == 'validate': worker(sys.argv[2], 0, 0, validate=True)
    elif cmd == 'summarize': summarize()
    else: raise ValueError(cmd)

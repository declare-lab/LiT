"""One TRACE sequence with portable-only saves and bounded temporary HF storage."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'scripts/local/tools'))
import trace_compact_checkpoints as compact

TASKS = ['C-STANCE', 'FOMC', 'MeetingBank', 'Py150', 'ScienceQA', 'NumGLUE-cm', 'NumGLUE-ds', '20Minuten']
EPOCHS = [5, 3, 7, 5, 3, 5, 5, 7]
SCORE_PY = os.environ.get('SCORE_PY', sys.executable)
MODELS = {
    'base': ('Qwen3-4B-Base', 'qwen3-4B', 'trace', True),
    'instruct': ('Qwen3-4B-Instruct-2507', 'qwen3-4B', 'trace', False),
    'qwen3-8b-base': ('Qwen3-8B-Base', 'qwen3-8B', 'trace', True),
    'qwen3.5-9b-base': ('Qwen3.5-9B-Base', 'qwen3.5-9B', 'trace-qwen3.5-9b', True),
}


def run_name(model, method, lr):
    raw = '-raw' if MODELS[model][3] else ''
    tag = 'lora-r1' if method == 'lora' else 'delta-d0.0005'
    return f'trace-{model}{raw}-{tag}-lr{lr}'


def now():
    return datetime.now(timezone.utc).isoformat()


def call(command, env, log):
    with Path(log).open('a') as f:
        subprocess.run(command, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('model', choices=MODELS)
    p.add_argument('method', choices=['lora', 'delta'])
    p.add_argument('lr')
    p.add_argument('gpu', type=int)
    p.add_argument('lane', type=int)
    p.add_argument('--profile-speed', action='store_true')
    a = p.parse_args()
    import torch
    torch.set_num_threads(2)
    model_dir, model_cfg, data, raw = MODELS[a.model]
    use_cache = False
    if a.profile_speed:
        from scripts.local.continual.sft_speed_preflight import ensure_profile
        profile = ensure_profile(a.model, a.method, a.gpu, a.lane, model_dir, model_cfg, data, raw)
        use_cache = profile['use_token_cache']
    name = run_name(a.model, a.method, a.lr)
    sequence = ROOT / 'runs' / name
    sequence.mkdir(exist_ok=True)
    env = dict(os.environ)
    env.update(CUDA_VISIBLE_DEVICES=str(a.gpu), CUDA_HOME='/usr/local/cuda-12.9',
               TRITON_LIBCUDA_PATH='/usr/local/nvidia/lib64', TOKENIZERS_PARALLELISM='false',
               PYTHONPATH=str(ROOT), RAW=str(int(raw)), SEED='1234',
               SGLANG_PORT=str(31000 + a.lane * 50), MODEL_CFG=model_cfg,
               SAVE_ADAPTER_ONLY='1', LORA_RANK='1', DENSITY='0.0005',
               FIXED='0', TEMPERATURE='0.1', MAX_NEW_TOKENS='512')
    env.update(RAW_SFT=str(int(raw)), ROLLOUT_FN=(
        'scripts.local.continual.cached_sft_rollout.generate_rollout' if use_cache else
        'scripts.local.continual.raw_sft_rollout.generate_rollout' if raw else
        'slime.rollout.sft_rollout.generate_rollout'))
    # Prevent inherited experiment overrides from silently changing this protocol.
    for key in ['LOAD_DIR', 'TOOL_KEY', 'NO_SHUFFLE', 'RECOMPUTE', 'MAX_TOKENS_PER_GPU']:
        env.pop(key, None)
    if a.model in ['qwen3-8b-base', 'qwen3.5-9b-base']:
        env.update(RECOMPUTE='1', MAX_TOKENS_PER_GPU='12288')
    initial = ROOT / 'model' / model_dir
    initial_eval = ROOT / 'runs' / f'trace-{a.model}{"-raw" if raw else ""}-init/eval'
    initial_eval.mkdir(parents=True, exist_ok=True)

    def generate(model, out, tasks):
        out.mkdir(parents=True, exist_ok=True)
        call([sys.executable, 'scripts/local/continual/generate.py', str(model), str(out),
              *[str(ROOT / 'data' / data / t / 'test.jsonl') for t in tasks]], env, out / 'generate.log')
        for task in tasks:
            source = ROOT / 'data' / data / task / 'test.jsonl'
            result = out / f'{task}.jsonl'
            if sum(1 for _ in source.open()) != sum(1 for _ in result.open()):
                raise ValueError(f'Incomplete predictions: {result}')

    def score(folder):
        call([SCORE_PY, 'scripts/local/continual/score_trace.py', str(folder)], env, sequence / 'scoring.log')

    with (sequence / 'sequence.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        # Serialize baseline generation for a model; all jobs get a complete baseline.
        with (initial_eval / '.lock').open('w') as baseline_lock:
            fcntl.flock(baseline_lock, fcntl.LOCK_EX)
            generate(initial, initial_eval / 'round-1', TASKS)
            score(initial_eval)
        evaluation = sequence / 'eval'
        evaluation.mkdir(exist_ok=True)
        link = evaluation / 'round-1'
        if not link.exists():
            link.symlink_to(initial_eval / 'round-1', target_is_directory=True)
        source = initial
        previous = None
        for k, epochs in enumerate(EPOCHS):
            run = ROOT / 'runs' / f'{name}-round{k}'
            run.mkdir(exist_ok=True)
            hf = run / 'hf'
            done = run / 'round_complete.json'
            if done.exists():
                if previous is not None:
                    compact.prune(previous)
                previous, source = run, hf
                continue
            compact.write_json(sequence / 'progress.json', {'round': k, 'phase': 'prepare', 'utc': now()})
            if previous is not None and not list(source.glob('*.safetensors')):
                compact.verify(previous, source)
            trained = run / 'training_complete.json'
            if not trained.exists():
                round_env = dict(env, SFT_DATA=f'{data}/round{k}', RUN_NAME=run.name,
                                 INIT_DIR=str(source), SAVE_HF=str(hf), SEED=str(42+k),
                                 DELTA_SEED=str(k), TEST_EVERY_STEPS='50')
                script = 'scripts/local/continual/sft_round.sh'
                if a.model == 'instruct':
                    script = 'scripts/local/sft_batch/run_sft.sh'
                    round_env['NO_SHUFFLE'] = '1'
                compact.write_json(sequence / 'progress.json', {'round': k, 'phase': 'train', 'utc': now()})
                # Snapshot shell source so later edits cannot alter a running shell stream.
                shell = (ROOT / script).read_text()
                (run / 'launcher_snapshot.sh').write_text(shell)
                call(['bash', '-c', shell, script, a.method, '128', a.lr, str(a.gpu), str(a.lane), str(5000 * epochs)],
                     round_env, run / 'launcher.log')
                if not list(run.glob('hf.megatron/iter_*/adapter_checkpoint.json')) or not list(hf.glob('*.safetensors')):
                    raise ValueError('Training did not produce a portable adapter and complete temporary HF export')
                if list(run.glob('hf.megatron/iter_*/*.distcp')):
                    raise ValueError('Full Megatron weights were unexpectedly saved')
                compact.complete_frozen_assets(run, source)
                compact.write_json(trained, {'base': str(source), 'round': k, 'utc': now(), 'adapter_only': True})
            compact.write_json(sequence / 'progress.json', {'round': k, 'phase': 'pack', 'utc': now()})
            if a.method == 'lora':
                compact.pack(run)
            else:
                compact.pack_delta(run, source)
            # Previous round can now be reconstructed from its portable archive.
            if previous is not None:
                compact.prune(previous)
            compact.write_json(sequence / 'progress.json', {'round': k, 'phase': 'eval', 'utc': now()})
            generate(hf, evaluation / f'round{k}', TASKS[:k+1])
            score(evaluation)
            stripped = ROOT / 'runs/trace-strip' / name
            for folder in evaluation.glob('round*'):
                for f in folder.glob('*.jsonl'):
                    dest = stripped / folder.name / f.name
                    if dest.exists():
                        continue
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with dest.open('w') as out:
                        for line in f.open():
                            row = json.loads(line)
                            row['prediction'] = row['prediction'].strip()
                            out.write(json.dumps(row, ensure_ascii=False) + '\n')
            score(stripped)
            compact.write_json(done, {'round': k, 'utc': now(), 'archive_verified': True, 'evaluation_complete': True})
            previous, source = run, hf
        if previous is not None:
            compact.prune(previous)
        compact.write_json(sequence / 'sequence_complete.json', {'rounds': 8, 'utc': now(), 'storage': 'portable adapters + compact archives; no full weight checkpoints'})
        compact.write_json(sequence / 'progress.json', {'round': 7, 'phase': 'completed', 'utc': now()})


if __name__ == '__main__':
    main()

"""Compare identical BF16 SFT updates with/without exact tokenization caching."""
import fcntl
import json
import math
import os
from pathlib import Path
import statistics
import subprocess

ROOT = Path(__file__).resolve().parents[3]
STATE = ROOT / 'runs/trace-union-4b-8b-9b-base-20261116'


def profile_path(model, method):
    return STATE / 'speed_profiles' / f'{model}-{method}.json'


def ensure_profile(model, method, gpu, lane, model_dir, model_cfg, data, raw):
    path = profile_path(model, method)
    path.parent.mkdir(exist_ok=True)
    with path.with_suffix('.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            return json.loads(path.read_text())
        target = ROOT / 'data' / f'trace-speed-probe-{model}-{method}'
        target.mkdir(exist_ok=True)
        with (ROOT / 'data' / data / 'round0/train.jsonl').open() as f:
            rows = [next(f) for _ in range(128)]
        # Repetition models the repeated epochs; this data is used only by the probe.
        (target / 'train.jsonl').write_text(''.join(rows * 5))
        # NLL diagnostics use the same DP scheduler as training and require
        # at least one global batch, even when periodic testing is disabled.
        (target / 'test.jsonl').write_text(''.join(rows))
        results = {}
        for variant in ['original', 'cached']:
            name = f'trace-speed-{model}-{method}-{variant}-20261116'
            run = ROOT / 'runs' / name
            run.mkdir(exist_ok=True)
            env = dict(os.environ)
            for key in ['SAVE_HF', 'LOAD_DIR', 'TOOL_KEY', 'RECOMPUTE', 'MAX_TOKENS_PER_GPU']:
                env.pop(key, None)
            env.update(INIT_DIR=str(ROOT/'model'/model_dir), MODEL_CFG=model_cfg,
                       SFT_DATA=target.name, RUN_NAME=name, SEED='42', DELTA_SEED='0',
                       LORA_RANK='1', DENSITY='0.0005', SAVE_ADAPTER_ONLY='0',
                       RAW_SFT=str(int(raw)), NO_SHUFFLE='1', TEST_EVERY_STEPS='100000',
                       ROLLOUT_FN=('scripts.local.continual.cached_sft_rollout.generate_rollout' if variant=='cached' else
                           'scripts.local.continual.raw_sft_rollout.generate_rollout' if raw else
                           'slime.rollout.sft_rollout.generate_rollout'))
            if model in ['qwen3-8b-base', 'qwen3.5-9b-base']:
                env.update(RECOMPUTE='1', MAX_TOKENS_PER_GPU='12288')
            script = 'scripts/local/sft_batch/run_sft.sh' if model=='instruct' else 'scripts/local/continual/sft_round.sh'
            with (run/'probe.log').open('a') as log:
                subprocess.run(['bash', '-c', (ROOT/script).read_text(), script, method, '128', '1e-4', str(gpu), str(lane), '640'],
                               cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            perf = {r['rollout_id']:r for r in map(json.loads,(run/'perf.jsonl').read_text().splitlines())}
            train = {r['step']:r for r in map(json.loads,(run/'metrics.jsonl').read_text().splitlines()) if 'train/loss' in r}
            if set(perf) != set(range(5)) or len(train)!=5:
                raise ValueError(f'Incomplete speed probe: {name}')
            results[variant] = {'run':name,'loss':[train[k]['train/loss'] for k in sorted(train)],
                                'grad_norm':[train[k]['train/grad_norm'] for k in sorted(train)],
                                'step_wall_seconds':statistics.median(perf[k]['perf/step_wall_time'] for k in range(1,5)),
                                'peak_gib':max(r['perf/device_peak_mem_gib'] for r in perf.values())}
        baseline, candidate = results['original'], results['cached']
        numeric = (all(math.isclose(a,b,rel_tol=1e-4,abs_tol=1e-5) for a,b in zip(baseline['loss'],candidate['loss'],strict=True)) and
                   all(math.isclose(a,b,rel_tol=1e-3,abs_tol=1e-5) for a,b in zip(baseline['grad_norm'],candidate['grad_norm'],strict=True)))
        use_cache = numeric and candidate['step_wall_seconds'] < baseline['step_wall_seconds'] * .99
        result = {'model':model,'method':method,'precision':'bf16','batch':128,'updates':5,
                  'same_input_tokens_and_masks':True,'numerically_consistent':numeric,
                  'use_token_cache':use_cache,'step_speedup':baseline['step_wall_seconds']/candidate['step_wall_seconds'],
                  'measurements':results,'fallback':'original tokenization if numerical or speed check fails'}
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(result,indent=2)+'\n');temporary.replace(path)
        return result

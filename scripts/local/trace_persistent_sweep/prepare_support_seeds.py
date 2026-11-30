"""Prepare isolated, audited support-seed repetitions of the completed LiT run."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import time

ROOT = Path(__file__).resolve().parents[3]
PY = ROOT / '.venv/bin/python'
REFERENCE = ROOT / 'runs/trace-8b-delta-persistent-alpha2-sweep-lr1e-3-seed42-20261120'
TEMPLATE = ROOT / 'runs/trace-persistent-alpha2-delta-lr1e-3-queue-20261120'
OUT = ROOT / 'runs/trace-8b-lit-support-seed-sweep-lr1e-3-20261121'


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')


def main():
    assert not OUT.exists(), 'Refuse to overwrite an existing experiment'
    assert (REFERENCE / 'sequence_complete.json').exists()
    original = json.loads((REFERENCE / 'plan.json').read_text())
    OUT.mkdir()
    groups = []
    processes = []
    fingerprints = list((ROOT / 'scripts/local/trace_persistent_sweep').glob('*.py'))
    fingerprints += [ROOT / p for p in [
        'scripts/local/continual/resident_sft.py', 'scripts/local/continual/trace_persistent_actor.py',
        'scripts/local/continual/raw_sft_rollout.py', 'scripts/local/continual/score_trace.py',
        'scripts/local/tools/trace_compact_checkpoints.py', 'slime/utils/delta_rl_selection.py',
        'slime/backends/megatron_utils/delta_rl.py', 'slime/backends/megatron_utils/model.py',
        'slime/backends/megatron_utils/actor.py', 'slime/backends/megatron_utils/loss.py',
        'slime/ray/rollout.py', 'slime/utils/data.py', 'scripts/models/qwen3-8B.sh',
    ]]
    for seed in range(43, 49):
        lane_id = (seed - 43) % 2
        gpus = list(range(lane_id * 4, lane_id * 4 + 4))
        sequence = ROOT / 'runs' / f'trace-8b-delta-persistent-lr1e-3-supportseed{seed}-trainseed42-20261121'
        group = ROOT / 'runs' / f'trace-lit-support-seed{seed}-queue-20261121'
        assert not sequence.exists() and not group.exists()
        sequence.mkdir()
        group.mkdir()
        job = dict(original, sequence=str(sequence), name=sequence.name,
                   coordinate_seed=seed, seed=42, rollout_seed=42, eval_seed=42,
                   fixed_seed42_coordinates=False, fixed_coordinates_within_sequence=True,
                   gpus=gpus, gpu=gpus[0], lane=11 + lane_id,
                   reference_sequence=str(REFERENCE),
                   lr_selection='Fixed best LiT sequential LR 1e-3 from completed seed42 sweep',
                   historical_seed_difference='Only coordinate selection seed varies; all other seeds remain42',
                   experiment='support_seed_robustness')
        write(sequence / 'plan.json', job)
        write(group / 'plan.json', dict(jobs=[job], protocol='persistent_adapter_optimizer_reset', seed=42,
                                      coordinate_seed=seed))
        for name in ['launch_queue.py', 'launcher_dp4.sh', 'postprocess.py', 'postprocess_dp4.py', 'generate_trace.py']:
            text = (TEMPLATE / name).read_text()
            if name == 'launch_queue.py':
                text = text.replace("SEED='42',DELTA_SEED='42'", "SEED=str(job['seed']),DELTA_SEED=str(job['coordinate_seed'])")
                assert "DELTA_SEED=str(job['coordinate_seed'])" in text
            if name == 'launcher_dp4.sh':
                text = text.replace('python -m scripts.local.trace_persistent_sweep.train',
                                    'python -m scripts.local.trace_persistent_sweep.support_seed_train')
                text = text.replace('RAY_TMPDIR=/tmp/sft$LANE', 'RAY_TMPDIR=/tmp/trace_support_20261121_$LANE')
                text = text.replace('SLIME_TRAIN_PORT_BASE=30000', 'SLIME_TRAIN_PORT_BASE=$((24000 + (LANE - 11) * 2000))')
            if name == 'postprocess.py':
                text = text.replace('trainable_parameters=job[\'trainable_parameters\'], seed=42,',
                                    'trainable_parameters=job[\'trainable_parameters\'], seed=42, coordinate_seed=job[\'coordinate_seed\'],')
            if name in ['postprocess.py', 'postprocess_dp4.py']:
                text = text.replace('sequences=2, rounds=16', 'sequences=len(jobs), rounds=8*len(jobs)')
            (group / name).write_text(text)
            fingerprints.append(group / name)
        fingerprints += [sequence / 'plan.json', group / 'plan.json']
        # Same original base and fixed evaluation seed: reuse measured baseline only.
        baseline = sequence / 'eval/round-1'
        shutil.copytree(REFERENCE / 'eval/round-1', baseline)
        write(sequence / 'baseline_reuse.json', dict(source=str(REFERENCE / 'eval/round-1'),
              reason='Same untrained base, fixed eval seed42, raw prompts, T0.1, max512; no trained model reused',
              sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in baseline.glob('*.jsonl')}))
        groups.append(dict(coordinate_seed=seed, lane_id=lane_id, gpus=gpus,
                           sequence=str(sequence), group=str(group)))
        env = dict(os.environ, TRACE_SEQUENCE=str(sequence), TRACE_EXPECTED_PARAMS='2727936',
                   TRACE_SUPPORT_PREFLIGHT_ONLY='1', SLIME_RESIDENT_DP='4', SEED='42', DELTA_SEED=str(seed),
                   RAW_SFT='1', DENSITY=str(job['density']), SFT_DATA='trace/round0',
                   RUN_NAME=sequence.name+'-round0', INIT_DIR=job['model'],
                   SAVE_HF=str(ROOT / 'runs' / (sequence.name+'-round0') / 'hf'),
                   SAVE_ADAPTER_ONLY='1', RECOMPUTE='1', MAX_TOKENS_PER_GPU='12288',
                   MODEL_CFG=job['model_cfg'], ROLLOUT_FN='scripts.local.continual.raw_sft_rollout.generate_rollout')
        for key in ['LOAD_DIR', 'TOOL_KEY', 'NO_SHUFFLE']:
            env.pop(key, None)
        with (group / 'cli_preflight.log').open('w') as log:
            proc = subprocess.Popen(['bash', str(group / 'launcher_dp4.sh'), 'delta', '128', '1e-3',
                                      ','.join(map(str, gpus)), str(job['lane']), '25000'],
                                     cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        processes.append((proc, sequence))
    for proc, sequence in processes:
        assert proc.wait() == 0, f'CLI preflight failed: {sequence}'
        assert (sequence / 'cli_preflight.json').exists()
    data = Path(original['data'])
    for k in range(8):
        fingerprints += [data / f'round{k}' / 'train.jsonl', data / f'round{k}' / 'test.jsonl']
    fingerprints += [data / task / 'test.jsonl' for task in original['tasks']]
    plan = dict(reference_sequence=str(REFERENCE), reused_seeds=[42], new_seeds=list(range(43, 49)),
                groups=groups, tasks=original['tasks'], lr='1e-3', method='LiT',
                model=original['model'], trainable_parameters=2727936, data=original['data'],
                training_seed=42, rollout_seed=42, evaluation_seed=42,
                variable='LiT coordinate-selection seed only', fixed_support_within_sequence=True,
                optimizer_reset_only_at_task_boundaries=True, created=time.time())
    write(OUT / 'plan.json', plan)
    fingerprints.append(OUT / 'plan.json')
    write(OUT / 'code_data_sha256.json', {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in fingerprints})
    write(OUT / 'preflight.json', dict(sequences=6, cli_verified=True, reference42_reused=True, utc=time.time()))
    print(str(OUT), flush=True)


if __name__ == '__main__':
    main()

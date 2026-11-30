"""Resident, seed-42 TRACE training; evaluation and packing run on other workers."""
import json
import os
from pathlib import Path
import time
from datetime import datetime, timezone

import ray

from scripts.local.continual.resident_sft import ResidentSFTActor, write
from scripts.local.continual.trace_persistent_actor import PersistentTraceActor
from slime.observability.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args


class TraceResidentActor(PersistentTraceActor):
    def configure_trace_round(self, folder, base, steps, test_path, initial=False):
        self.args.num_rollout = steps
        self.args.train_iters = steps
        self.args.lr_decay_iters = steps
        os.environ['SLIME_SFT_TEST_DATA'] = test_path
        if hasattr(self, '_sft_test_tasks'):
            del self._sft_test_tasks
        if not initial:
            self.set_round_output(folder, base)
        trainable = sum(p.numel() for chunk in self.model for p in chunk.parameters() if p.requires_grad)
        expected = int(os.environ['TRACE_EXPECTED_PARAMS'])
        assert trainable == expected, (trainable, expected)
        assert self.args.lora_rank == 1 if self.args.lora_rank else True
        if self.args.lora_rank: assert self.args.lora_alpha == 2
        return {'trainable_parameters': trainable, 'expected_parameters': expected,
                'pid': os.getpid(), 'lr': self.args.lr, 'seed': self.args.seed,
                'coordinate_seed': self.args.delta_rl_random_seed, 'updates': steps}


def main(args, *, actor_cls=TraceResidentActor, adapter_only=True):
    from scripts.local.tools import trace_compact_checkpoints as compact
    configure_logger()
    sequence = Path(os.environ['TRACE_SEQUENCE'])
    plan = json.loads((sequence / 'plan.json').read_text())
    pgs = create_placement_groups(args)
    init_tracking(args)
    rollout, _ = create_rollout_manager(args, pgs['rollout'])
    group, critic = create_training_models(args, pgs, rollout, actor_cls=actor_cls)
    actors = group._actor_handlers
    assert critic is None and len(actors) == plan.get('data_parallel_size', 1)

    def collective(method, *values, **kwargs):
        return ray.get([getattr(actor, method).remote(*values, **kwargs) for actor in actors])

    identities = collective('capture_round_initialization')
    identity = identities[0]
    write(sequence / 'initialization_audit.json', dict(ranks=identities))
    base = args.hf_checkpoint
    previous_export = None
    start = plan.get('start_round', 0)
    for k in range(start, len(plan['tasks'])):
        task = plan['tasks'][k]
        folder = sequence.parent / f'{sequence.name}-round{k}'
        folder.mkdir(exist_ok=True)
        assert not (folder / 'test_nll.jsonl').exists(), f'Refuse to overwrite round {k}'
        data = Path(plan['data']) / f'round{k}'
        steps = 5000 * plan['epochs'][k] // args.global_batch_size
        settings = collective('configure_trace_round',
            str(folder), base, steps, str(data / 'test.jsonl'), initial=k == start)
        details = settings[0]
        if k > start:
            transitions = collective('reset_optimizer_only')
            checks = collective('verify_export', previous_export)
            for transition, check, ident in zip(transitions, checks, identities, strict=True):
                assert transition['pid'] == ident['pid']
                transition.update(check)
            write(folder / 'resident_transition.json', dict(ranks=transitions, data_parallel_size=len(actors)))
            ray.get(rollout.begin_resident_sft_round.remote(
                str(data / 'train.jsonl'), str(folder), str(folder / 'hf.megatron')))
        os.environ['SLIME_RUN_DIR'] = str(folder)
        test_refs = ray.get(rollout.sft_test_data.remote(str(data / 'test.jsonl')))
        write(folder / 'effective_settings.json', dict(details, task=task, base=base, resident=True,
            precision='bf16', batch=args.global_batch_size, density=args.delta_rl_density,
            data=str(data), rollout_seed=args.rollout_seed, data_parallel_size=len(actors), ranks=settings))
        write(sequence / 'train_progress.json', dict(round=k, task=task, phase='training',
            actor_pid=identity['pid'], utc=datetime.now(timezone.utc).isoformat()))
        started = time.monotonic()
        group.sft_test_nll(0, test_refs)
        for step in range(steps):
            batch = ray.get(rollout.generate.remote(step))
            ray.get(group.async_train(step, batch))
            if (step + 1) % 50 == 0 or step == steps - 1:
                group.sft_test_nll((step + 1) * args.rollout_batch_size, test_refs)
            ray.get(rollout.cleanup_rollout_data.remote(step))
            group.clear_memory()
            group.update_weights()
            if step % 5 == 0 or step == steps - 1:
                write(sequence / 'train_progress.json', dict(round=k, task=task, phase='training', step=step+1, total_steps=steps, seconds=time.monotonic()-started))
        group.save_model(steps - 1, force_sync=True)
        ray.get(rollout.save.remote(steps - 1))
        compact.complete_frozen_assets(folder, base)
        if adapter_only:
            assert list(folder.glob('hf.megatron/iter_*/adapter_checkpoint.json'))
        assert not list(folder.glob('hf.megatron/iter_*/*.distcp'))
        write(folder / 'training_complete.json', dict(base=base, round=k, adapter_only=adapter_only,
            resident=True, updates=steps, train_eval_save_seconds=time.monotonic()-started,
            utc=datetime.now(timezone.utc).isoformat()))
        previous_export = str(folder / 'hf')
        if plan.get('eval_at_task_boundary', False):
            # All four cards keep the training weights resident. Evaluation
            # borrows their remaining memory while the train ranks are idle.
            group.clear_memory()
            write(sequence / 'eval_gate.json', dict(round=k, phase='waiting', utc=datetime.now(timezone.utc).isoformat()))
            write(sequence / 'train_progress.json', dict(round=k, task=task, phase='evaluation',
                actor_pid=identity['pid'], data_parallel_size=len(actors)))
            while not (sequence / 'eval' / f'round{k}' / 'complete.json').exists():
                if (sequence / 'evaluation_failed.json').exists():
                    raise RuntimeError('Evaluation failed; checkpoint preserved at task boundary')
                time.sleep(2)
            write(sequence / 'eval_gate.json', dict(round=k, phase='completed'))
    write(sequence / 'training_complete.json', dict(rounds=8, actor_pid=identity['pid'],
        utc=datetime.now(timezone.utc).isoformat()))
    write(sequence / 'train_progress.json', dict(round=7, phase='completed'))
    ray.get(rollout.dispose.remote())
    finish_tracking(args)
    ray.shutdown()


if __name__ == '__main__':
    main(parse_args())

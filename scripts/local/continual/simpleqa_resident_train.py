"""Parameter-matched SimpleQA sequences with resident data-parallel actors."""
import json
import os
from pathlib import Path
from datetime import datetime, timezone

import ray

from scripts.local.continual.resident_sft import ResidentSFTActor, write
from slime.backends.megatron_utils.update_weight.common import named_params_and_buffers
from slime.observability.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args


class SimpleQAActor(ResidentSFTActor):
    def capture_round_initialization(self):
        identity = super().capture_round_initialization()
        count = sum(p.numel() for chunk in self.model for p in chunk.parameters() if p.requires_grad)
        assert count == int(os.environ['SIMPLEQA_EXPECTED_PARAMS']), count
        identity.update(trainable_parameters=count, lr=self.args.lr, seed=self.args.seed,
            coordinate_seed=self.args.delta_rl_random_seed if not self.args.lora_rank else None,
            lora_init_seed=self.args.lora_init_seed if self.args.lora_rank else None)
        return identity


def main(args):
    from scripts.local.tools import trace_compact_checkpoints as compact
    configure_logger()
    sequence = Path(os.environ['SIMPLEQA_SEQUENCE'])
    plan = json.loads((sequence / 'plan.json').read_text())
    assert args.num_rollout == plan['updates_per_round'] == 80
    assert args.global_batch_size == args.rollout_batch_size == plan['batch'] == 128
    pgs = create_placement_groups(args)
    init_tracking(args)
    rollout, _ = create_rollout_manager(args, pgs['rollout'])
    group, critic = create_training_models(args, pgs, rollout, actor_cls=SimpleQAActor)
    actors = group._actor_handlers
    assert critic is None and len(actors) == plan['data_parallel_size'] == 4

    def collective(method, *values):
        return ray.get([getattr(actor, method).remote(*values) for actor in actors])

    identities = collective('capture_round_initialization')
    test_refs = ray.get(rollout.sft_test_data.remote(os.environ['SLIME_SFT_TEST_DATA']))
    base = args.hf_checkpoint
    for k in range(plan['rounds']):
        folder = sequence.parent / f'{sequence.name}-round{k}'
        folder.mkdir(exist_ok=True)
        assert not (folder / 'test_nll.jsonl').exists(), f'Refuse to overwrite round{k}'
        if k:
            transitions = collective('merge_and_reset')
            checks = collective('verify_export', base)
            for ident, transition, check in zip(identities, transitions, checks, strict=True):
                assert transition['pid'] == ident['pid']
                transition.update(check)
            write(folder / 'resident_transition.json', dict(ranks=transitions, data_parallel_size=len(actors)))
            collective('set_round_output', str(folder), base)
            ray.get(rollout.begin_resident_sft_round.remote(str(Path(plan['data']) / f'round{k}/train.jsonl'),
                str(folder), str(folder / 'hf.megatron')))
        os.environ['SLIME_RUN_DIR'] = str(folder)
        write(folder / 'effective_settings.json', dict(ranks=identities, method=plan['method'],
            lr=args.lr, batch=128, data_parallel_size=4, trainable_parameters=plan['trainable_parameters'],
            seed=42, rollout_seed=args.rollout_seed, base=base, data=str(Path(plan['data'])/f'round{k}'),
            eval_all_four_chunks=True, resident=True, precision='bf16'))
        write(sequence / 'train_progress.json', dict(round=k, phase='training', utc=datetime.now(timezone.utc).isoformat()))
        group.sft_test_nll(0, test_refs)
        for step in range(args.num_rollout):
            batch = ray.get(rollout.generate.remote(step))
            ray.get(group.async_train(step, batch))
            if (step + 1) % plan['eval_interval_updates'] == 0 or step == args.num_rollout - 1:
                group.sft_test_nll((step + 1) * args.rollout_batch_size, test_refs)
            ray.get(rollout.cleanup_rollout_data.remote(step))
            group.clear_memory()
            group.update_weights()
        group.save_model(args.num_rollout - 1, force_sync=True)
        ray.get(rollout.save.remote(args.num_rollout - 1))
        compact.complete_frozen_assets(folder, base)
        assert list(folder.glob('hf.megatron/iter_*/adapter_checkpoint.json'))
        assert not list(folder.glob('hf.megatron/iter_*/*.distcp'))
        write(folder / 'training_complete.json', dict(round=k, base=base, adapter_only=True, resident=True,
            updates=args.num_rollout, utc=datetime.now(timezone.utc).isoformat()))
        base = str(folder / 'hf')
    write(sequence / 'training_complete.json', dict(rounds=4, updates=320, utc=datetime.now(timezone.utc).isoformat()))
    write(sequence / 'train_progress.json', dict(round=3, phase='completed'))
    ray.get(rollout.dispose.remote())
    finish_tracking(args)
    ray.shutdown()


if __name__ == '__main__':
    main(parse_args())

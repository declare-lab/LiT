"""Resident TRACE trainer with independent and persistent protocols."""
import os
import time
from pathlib import Path

import ray
from scripts.local.trace_pipeline.actor import IndependentActor
from scripts.local.trace_pipeline.common import read, write
from scripts.local.tools import trace_compact_checkpoints as compact
from slime.observability.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args


class Actor(IndependentActor):
    def begin_task(self, k, folder, steps, test_path, previous):
        plan = read(Path(os.environ['TRACE_SEQUENCE']) / 'plan.json')
        if plan['protocol'] == 'independent':
            result = self.begin_independent_task(k, folder, steps, test_path)
            if plan.get('reference_sequence'):
                ref=Path(plan['reference_sequence'])
                old=read(ref.parent/f'{ref.name}-round{k}'/'independence_audit.json')['ranks'][0]
                assert result['signature']==old['signature'], 'LR changed initialization/support'
        else:
            self.args.num_rollout = self.args.train_iters = self.args.lr_decay_iters = steps
            os.environ['SLIME_SFT_TEST_DATA'] = test_path
            if hasattr(self, '_sft_test_tasks'): del self._sft_test_tasks
            self.set_round_output(folder, self._original_base)
            result = self.reset_optimizer_only()
            result.update(self.verify_export(previous or self._original_base))
        count = sum(p.numel() for c in self.model for p in c.parameters() if p.requires_grad)
        assert count == plan['trainable_parameters']
        assert self.args.lr == float(plan['lr'])
        if self.args.lora_rank: assert self.args.lora_rank == 1 and self.args.lora_alpha == 2
        return dict(result, parameters=count, lr=self.args.lr, task=k)


def main(args):
    seq = Path(os.environ['TRACE_SEQUENCE']); plan = read(seq / 'plan.json')
    assert args.seed == args.rollout_seed == 42
    assert args.actor_num_gpus_per_node == 4 and args.global_batch_size == 128
    assert args.lr == float(plan['lr'])
    if os.environ.get('TRACE_CLI_ONLY') == '1':
        write(seq / 'cli_preflight.json', {k:getattr(args,k) for k in
              ['seed','rollout_seed','lr','lora_rank','lora_alpha','delta_rl_density','delta_rl_random_seed',
               'actor_num_gpus_per_node','global_batch_size','hf_checkpoint']})
        return
    configure_logger(); pgs = create_placement_groups(args); init_tracking(args)
    rollout, _ = create_rollout_manager(args, pgs['rollout'])
    group, critic = create_training_models(args, pgs, rollout, actor_cls=Actor)
    actors = group._actor_handlers
    assert critic is None and len(actors) == 4
    def collective(method, *a):
        return ray.get([getattr(worker, method).remote(*a) for worker in actors])
    identities=collective('capture_round_initialization')
    if plan.get('reference_sequence'):
        old=read(Path(plan['reference_sequence'])/'initialization_audit.json')['ranks'][0]['optimizer_reset_preflight']
        for r in identities:
            for key in ['parameters_sha256','support_sha256']:
                assert r['optimizer_reset_preflight'][key]==old[key], 'LR changed initial adapter'
    write(seq / 'initialization_audit.json', dict(ranks=identities))
    previous = None
    for k, task in enumerate(plan['tasks']):
        folder = seq.parent / f'{seq.name}-round{k}'; folder.mkdir(exist_ok=True)
        assert not (folder / 'training_complete.json').exists(), 'Refuse overwrite; use a new attempt'
        data = Path(plan['data']) / f'round{k}'; steps = plan['steps'][k]
        settings = collective('begin_task', k, str(folder), steps, str(data / 'test.jsonl'), previous)
        write(folder / 'independence_audit.json' if plan['protocol']=='independent' else folder/'transition.json', dict(ranks=settings))
        if k:
            ray.get(rollout.begin_resident_sft_round.remote(str(data/'train.jsonl'), str(folder), str(folder/'hf.megatron')))
        test_refs = ray.get(rollout.sft_test_data.remote(str(data/'test.jsonl')))
        group.sft_test_nll(0, test_refs)
        for step in range(steps):
            batch = ray.get(rollout.generate.remote(step))
            ray.get(group.async_train(step, batch))
            if (step+1)%50 == 0 or step == steps-1:
                group.sft_test_nll((step+1)*128, test_refs)
            ray.get(rollout.cleanup_rollout_data.remote(step))
            group.clear_memory(); group.update_weights()
            if step%5 == 0 or step==steps-1:
                write(seq/'train_progress.json', dict(phase='training', task=task, round=k, step=step+1, total_steps=steps, utc=time.time()))
        collective('save_canonical_delta', str(folder))
        group.save_model(steps-1, force_sync=True)
        ray.get(rollout.save.remote(steps-1))
        compact.complete_frozen_assets(folder, args.hf_checkpoint)
        write(folder/'training_complete.json', dict(round=k, updates=steps, base=args.hf_checkpoint))
        previous = str(folder/'hf')
        if plan['protocol']=='sequential':
            group.clear_memory()
            write(seq/'train_progress.json', dict(phase='evaluation', round=k, task=task, utc=time.time()))
            write(seq/'eval_gate.json', dict(round=k, phase='waiting'))
            started = time.monotonic()
            while not (seq/'eval'/f'round{k}'/'complete.json').exists():
                if (seq/'evaluation_failed.json').exists(): raise RuntimeError('Evaluation failed')
                if time.monotonic()-started > 7200: raise TimeoutError('Task-boundary evaluation exceeded 2h')
                time.sleep(2)
    write(seq/'training_complete.json', dict(rounds=len(plan['tasks']), utc=time.time()))
    write(seq/'train_progress.json', dict(phase='completed', utc=time.time()))
    ray.get(rollout.dispose.remote()); finish_tracking(args); ray.shutdown()


if __name__ == '__main__': main(parse_args())

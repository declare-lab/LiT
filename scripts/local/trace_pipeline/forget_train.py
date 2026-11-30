"""DP4 persistent adapter A -> B; compact checkpoints every 1,000 B examples."""
import json
import math
import os
import time
from pathlib import Path

import ray
import torch

from scripts.local.continual.trace_persistent_actor import PersistentTraceActor
from scripts.local.trace_pipeline.actor import IndependentActor
from scripts.local.trace_pipeline.common import write
from slime.observability.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args


def cpu_copy(value):
    if torch.is_tensor(value):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {k: cpu_copy(v) for k, v in value.items()}
    if isinstance(value, list):
        return [cpu_copy(v) for v in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(v) for v in value)
    return value


class ForgetActor(PersistentTraceActor):
    def retention_nll(self, rollout_data_ref):
        """Answer content/EOS separately, evaluated on the actual live training function."""
        from slime.backends.megatron_utils.model import forward_only
        from slime.backends.megatron_utils.loss import get_log_probs_and_entropy
        from slime.backends.megatron_utils.data import get_data_iterator
        data = self._get_rollout_data(rollout_data_ref)
        output = forward_only(get_log_probs_and_entropy, self.args, self.model,
                              get_data_iterator(data), data['num_microbatches'])
        sums = torch.zeros(5, dtype=torch.float64, device='cuda')
        for lp, mask in zip(output['log_probs'], data['loss_masks'], strict=True):
            lp, mask = lp.double(), mask.double()
            assert mask[-1].item() == 1 and mask[:-1].sum().item() > 0
            content = -(lp[:-1]*mask[:-1]).sum()
            tokens = mask[:-1].sum()
            sums[0] += content
            sums[1] += tokens
            sums[2] -= lp[-1]
            sums[3] += 1
            sums[4] += content/tokens
        torch.distributed.all_reduce(sums)
        assert int(sums[3].item()) == 100
        return dict(content_nll=(sums[0]/sums[1]).item(),
                    test_nll=((sums[0]+sums[2])/(sums[1]+sums[3])).item(),
                    eos_nll=(sums[2]/sums[3]).item(),
                    mean_example_nll=(sums[4]/sums[3]).item(),examples=100)

    def capture_round_initialization(self):
        result = super().capture_round_initialization()
        count = sum(p.numel() for chunk in self.model for p in chunk.parameters() if p.requires_grad)
        assert count == int(os.environ['TRACE_EXPECTED_PARAMS'])
        if self.args.lora_rank:
            assert self.args.lora_rank == 1 and self.args.lora_alpha == 2
        return dict(result, parameters=count, lr=self.args.lr)

    def configure_stage(self, folder, steps, reset=False):
        self.set_round_output(folder, self._original_base)
        self.args.save_hf = None
        self.args.num_rollout = self.args.train_iters = self.args.lr_decay_iters = steps
        if reset:
            return self.reset_optimizer_only()
        return self.signature()

    @torch.no_grad()
    def snapshot(self, folder, step):
        from slime.backends.megatron_utils.adapter_checkpoint import save_adapter_only
        from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
        import random
        import numpy as np
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        previous_save = self.args.save
        signature = self.signature()
        assert signature['support_sha256'] == self._fixed_signature['support_sha256']
        assert signature['parameter_ids'] == self._fixed_signature['parameter_ids']
        self.args.save = str(folder/'native')
        save_adapter_only(self.args, self.model, step)
        self.args.save = previous_save
        IndependentActor.save_canonical_delta(self, str(folder))
        rank = torch.distributed.get_rank()
        # Small adapter optimizer state only, no full frozen-base duplication.
        state = dict(optimizer=cpu_copy(self.optimizer.state_dict()),
                     scheduler=self.opt_param_scheduler.state_dict(),
                     torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state(),
                     tracker_rng=get_cuda_rng_tracker().get_states(),
                     python_rng=random.getstate(), numpy_rng=np.random.get_state())
        target = folder/f'optimizer_rank{rank}.pt'
        torch.save(state, target.with_suffix('.tmp'))
        target.with_suffix('.tmp').replace(target)
        torch.distributed.barrier()
        assert signature == self.signature(), 'Snapshot modified live training parameters'
        return dict(rank=rank, signature=signature,
                    optimizer_id=id(self.optimizer), scheduler_steps=self.opt_param_scheduler.num_steps)


def main(args):
    configure_logger()
    seq = Path(os.environ['FORGET_SEQUENCE'])
    plan = json.loads((seq/'plan.json').read_text())
    manifest = json.loads((Path(plan['data'])/'manifest.json').read_text())
    assert args.global_batch_size == args.rollout_batch_size == 100
    assert args.lr == float(plan['lr']) and args.seed == args.rollout_seed == 42
    pgs = create_placement_groups(args)
    init_tracking(args)
    rollout, _ = create_rollout_manager(args, pgs['rollout'])
    group, critic = create_training_models(args, pgs, rollout, actor_cls=ForgetActor)
    actors = group._actor_handlers
    assert critic is None and len(actors) == 4

    def collective(method, *a, **kw):
        return ray.get([getattr(actor, method).remote(*a, **kw) for actor in actors])

    def wait_eval(stage):
        start = time.monotonic()
        while not (seq/'evaluation'/stage/'complete.json').exists():
            if (seq/'evaluation_failed.json').exists():
                raise RuntimeError((seq/'evaluation_failed.json').read_text())
            if time.monotonic()-start > 7200:
                raise TimeoutError(f'Evaluation did not complete: {stage}')
            time.sleep(2)

    identities = collective('capture_round_initialization')
    write(seq/'initialization_audit.json', dict(ranks=identities, plan=plan))
    test_refs = ray.get(rollout.sft_test_data.remote(str(Path(plan['data'])/'A/test.jsonl')))
    def native_nll():
        # Each worker selects its own DP shard inside _get_rollout_data.
        values = collective('retention_nll', test_refs)
        assert all(v == values[0] for v in values)
        return values[0]

    base_nll = native_nll()
    write(seq/'base_native_nll.json', base_nll)
    wait_eval('base')
    optimizer_ids = None

    def checkpoint(stage, b_count, step, folder):
        nonlocal optimizer_ids
        before = time.monotonic()
        nll = native_nll()
        snap = seq/'checkpoints'/stage
        ranks = collective('snapshot', str(snap), step)
        if stage.startswith('B'):
            ids = [r['optimizer_id'] for r in ranks]
            if optimizer_ids is None:
                optimizer_ids = ids
            assert ids == optimizer_ids, 'B optimizer unexpectedly replaced'
        ray.get(rollout.save.remote(step))
        write(snap/'ready.json', dict(stage=stage, B_examples=b_count, step=step, ranks=ranks,
              native_A_nll=nll, original_base=plan['model'], seconds=time.monotonic()-before))
        write(seq/'train_progress.json', dict(stage=stage, phase='evaluation', B_examples=b_count))
        group.clear_memory()
        wait_eval(stage)

    for stage, size in [('A', manifest['A_presentations']), ('B', manifest['B_unique'])]:
        folder = seq/stage
        folder.mkdir(exist_ok=True)
        steps = math.ceil(size/100)
        settings = collective('configure_stage', str(folder), steps, reset=stage=='B')
        write(folder/'transition.json', dict(ranks=settings, reset_optimizer_only=stage=='B'))
        if stage == 'B':
            ray.get(rollout.begin_resident_sft_round.remote(str(Path(plan['data'])/'B/train.jsonl'),
                str(folder), str(folder/'state')))
        for step in range(steps):
            batch = ray.get(rollout.generate.remote(step))
            ray.get(group.async_train(step, batch))
            ray.get(rollout.cleanup_rollout_data.remote(step))
            group.clear_memory()
            group.update_weights()
            consumed = min((step+1)*100, size)
            write(seq/'train_progress.json', dict(stage=stage, phase='training', step=step+1,
                  total_steps=steps, examples=consumed, B_total=manifest['B_unique'], utc=time.time()))
            if stage == 'A' and (step+1)%10 == 0:
                group.sft_test_nll(consumed, test_refs)
            if stage == 'A' and consumed == size:
                checkpoint('after_A', 0, step+1, folder)
            if stage == 'B' and (consumed%1000 == 0 or consumed == size):
                checkpoint(f'B{consumed:06d}', consumed, step+1, folder)
        write(folder/'complete.json', dict(examples=size, updates=steps))
    write(seq/'training_complete.json', dict(B_examples=manifest['B_unique'], utc=time.time()))
    ray.get(rollout.dispose.remote())
    finish_tracking(args)
    ray.shutdown()


if __name__ == '__main__':
    args = parse_args()
    if os.environ.get('FORGET_PREFLIGHT_ONLY') == '1':
        assert args.seed == args.rollout_seed == 42
        assert args.global_batch_size == args.rollout_batch_size == 100
        assert args.save_adapter_only and args.save_hf is None
        assert args.bf16 and args.loss_type == 'sft_loss' and args.debug_train_only
        assert not args.rollout_shuffle and not args.offload_train
        assert args.actor_num_gpus_per_node == 4
        if args.lora_rank:
            assert args.lora_rank == 1 and args.lora_alpha == 2 and args.lora_init_seed == 42
        else:
            assert args.delta_rl_random_seed == 42 and args.delta_rl_execution == 'merged'
        write(Path(os.environ['FORGET_SEQUENCE'])/'cli_preflight.json', {
            k:getattr(args,k) for k in ['lr','seed','rollout_seed','global_batch_size',
                'actor_num_gpus_per_node','lora_rank','lora_alpha','lora_init_seed',
                'delta_rl_density','delta_rl_random_seed','delta_rl_execution',
                'save_adapter_only','bf16','rollout_shuffle','rollout_function_path']})
    else:
        main(args)

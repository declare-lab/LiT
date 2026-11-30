"""Resident SimpleQA task sequence; the normal train.py path is unchanged.

Round boundaries retain the historical BF16 merge, fresh seed-42 adapter,
fresh Adam and dataset reset. HF exports are retained temporarily for archive
verification, but are never reloaded between resident rounds.
"""
import copy
import dataclasses
import gc
import json
import os
from pathlib import Path
import random
import time

import numpy as np
import ray
import torch

from slime.backends.megatron_utils.actor import MegatronTrainRayActor
from slime.backends.megatron_utils.update_weight.common import named_params_and_buffers
from slime.observability.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args


def write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj, indent=2) + '\n')
    tmp.replace(path)


class ResidentSFTActor(MegatronTrainRayActor):
    def capture_round_initialization(self):
        a = self.args
        assert a.debug_train_only and a.loss_type == 'sft_loss'
        assert not a.offload_train and not a.use_critic
        assert torch.distributed.get_world_size() == int(os.environ.get('SLIME_RESIDENT_DP', '1'))
        assert a.tensor_model_parallel_size == a.pipeline_model_parallel_size == a.context_parallel_size == 1
        assert a.seed == 42 and a.hidden_dropout == 0 and a.attention_dropout == 0
        assert a.lr_decay_style == 'constant' and not a.use_stateless_adam
        assert not a.overlap_param_gather and not a.use_precision_aware_optimizer
        if a.lora_rank:
            assert a.lora_init_seed == 42 and not a.lora_fp8_base
        else:
            assert a.delta_rl_selection == 'random' and a.delta_rl_random_seed == 42
            assert a.delta_rl_execution == 'merged' and not a.delta_rl_fp8_base
        self._initial_adapter = {
            n: p.detach().clone() for n, p in named_params_and_buffers(a, self.model) if p.requires_grad
        }
        assert self._initial_adapter
        self._cpu_rng = torch.get_rng_state()
        self._cuda_rng = torch.cuda.get_rng_state()
        self._python_rng = random.getstate()
        self._numpy_rng = np.random.get_state()
        from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
        self._tracker_rng = copy.deepcopy(get_cuda_rng_tracker().get_states())
        return {'pid': os.getpid(), 'adapter_tensors': len(self._initial_adapter),
                'rank': torch.distributed.get_rank(), 'world_size': torch.distributed.get_world_size()}

    @torch.no_grad()
    def merge_and_reset(self):
        """Use exactly the HF export merge, then reset only adapter/Adam state."""
        started = time.monotonic()
        from slime.backends.megatron_utils.lora import merge_lora_weight
        from slime.backends.megatron_utils.delta_rl import sync_merged_delta_rl_weights
        weights = dict(named_params_and_buffers(self.args, self.model))
        merged_tensors = 0
        if self.args.lora_rank:
            for name, tensor in weights.items():
                merged = merge_lora_weight(self.args, name, tensor, weights)
                if merged is not tensor:
                    tensor.copy_(merged)
                    merged_tensors += 1
        else:
            sync_merged_delta_rl_weights(self.args, self.model)
            for chunk in self.model:
                for module in chunk.modules():
                    adapter = getattr(module, 'delta_rl', None)
                    if adapter is not None:
                        adapter.base_values.copy_(module.weight.view(-1)[adapter.linear_indices.long()])
                        # Fixed seed + random support: CSR/CSC indices are identical every round.
                        assert adapter.ready
                        merged_tensors += 1
        for name, initial in self._initial_adapter.items():
            weights[name].copy_(initial)
        sync_merged_delta_rl_weights(self.args, self.model)
        # Reuse DDP/parameter buffers; construct fresh Adam master weights and moments.
        from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
        from slime.backends.megatron_utils.model import get_optimizer_param_scheduler
        self.optimizer.zero_grad()
        for chunk in self.model:
            chunk.zero_grad_buffer()
        del self.opt_param_scheduler, self.optimizer
        gc.collect()
        config = OptimizerConfig(**{
            f.name: getattr(self.args, f.name) for f in dataclasses.fields(OptimizerConfig)
            if hasattr(self.args, f.name)
        })
        config.timers = None
        self.optimizer = get_megatron_optimizer(
            config=config, model_chunks=self.model,
            use_gloo_process_groups=self.args.enable_gloo_process_groups,
            **({'config_overrides': {}} if self.args.delta_rl_density else {}),
        )
        self.opt_param_scheduler = get_optimizer_param_scheduler(self.args, self.optimizer)
        self.optimizer.reload_model_params()
        for opt in getattr(self.optimizer, 'chained_optimizers', [self.optimizer]):
            assert opt.optimizer is None or not opt.optimizer.state, 'Fresh Adam must have no inherited moments'
        assert self.opt_param_scheduler.num_steps == 0
        torch.set_rng_state(self._cpu_rng)
        torch.cuda.set_rng_state(self._cuda_rng)
        random.setstate(self._python_rng)
        np.random.set_state(self._numpy_rng)
        from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
        get_cuda_rng_tracker().set_states(copy.deepcopy(self._tracker_rng))
        self.weights_backuper.backup('actor')
        return {'pid': os.getpid(), 'merged_tensors': merged_tensors,
                'merge_reset_seconds': time.monotonic() - started,
                'fresh_optimizer': True, 'reused_sparse_indices': not bool(self.args.lora_rank)}

    def verify_export(self, export_path):
        """Check every HF tensor against the preceding round's saved merged weights."""
        from contextlib import ExitStack
        from safetensors import safe_open
        from slime.backends.megatron_utils.update_weight.hf_weight_iterator_direct import HfWeightIteratorDirect
        path = Path(export_path)
        index = json.loads((path / 'model.safetensors.index.json').read_text())['weight_map']
        iterator = HfWeightIteratorDirect(
            args=self.args, model=self.model,
            model_name=type(self.hf_config).__name__.lower() if self.args.model_name is None else self.args.model_name,
            quantization_config=None, transform_ue8m0=False,
        )
        seen = set()
        with ExitStack() as stack:
            files = {}
            for chunk in iterator.get_hf_weight_chunks(
                dict(named_params_and_buffers(self.args, self.model)), progress_desc='Verify resident merge'
            ):
                for name, tensor in chunk:
                    shard = index[name]
                    if shard not in files:
                        files[shard] = stack.enter_context(safe_open(str(path / shard), framework='pt', device='cpu'))
                    expected = files[shard].get_tensor(name)
                    actual = tensor.detach().cpu()
                    assert actual.dtype == expected.dtype and torch.equal(actual, expected), name
                    seen.add(name)
        assert seen == {n for n in index if not n.startswith(('model.visual.', 'mtp.'))}
        return {'verified_text_tensors': len(seen), 'bitwise_equal_to_saved_export': True}

    def set_round_output(self, folder, base):
        folder = Path(folder)
        self.args.hf_checkpoint = base
        self.args.save_hf = str(folder / 'hf')
        self.args.save = str(folder / 'hf.megatron')
        os.environ['SLIME_RUN_DIR'] = str(folder)
        os.environ['TENSORBOARD_DIR'] = str(folder / 'tensorboard')
        # Keep per-round tracking files separate despite resident processes.
        if self.args.use_tensorboard:
            from slime.observability.tensorboard_utils import _TensorboardAdapter
            tb = _TensorboardAdapter(self.args)
            tb.finish()
            tb._initialize(self.args.tb_project_name, folder.name)
        if self.args.use_wandb:
            finish_tracking(self.args)
            self.args.wandb_group = folder.name
            self.args.wandb_dir = str(folder / 'tracking')
            init_tracking(self.args, primary=False, role='actor')


def train(args):
    import re
    from datetime import datetime, timezone
    from scripts.local.tools import trace_compact_checkpoints as compact
    configure_logger()
    first_folder = Path(os.environ['SLIME_RUN_DIR'])
    match = re.fullmatch(r'(.+)-round(\d+)', first_folder.name)
    assert match
    prefix, start = match[1], int(match[2])
    end = int(os.environ.get('SLIME_RESIDENT_ROUNDS', '4'))
    assert 0 <= start < end <= 4
    pgs = create_placement_groups(args)
    init_tracking(args)
    rollout, _ = create_rollout_manager(args, pgs['rollout'])
    group, critic = create_training_models(args, pgs, rollout, actor_cls=ResidentSFTActor)
    assert critic is None and len(group._actor_handlers) == 1
    actor = group._actor_handlers[0]
    identity = ray.get(actor.capture_round_initialization.remote())
    test_refs = ray.get(rollout.sft_test_data.remote(os.environ['SLIME_SFT_TEST_DATA']))
    data_root = Path(args.prompt_data).parent.parent
    base = args.hf_checkpoint
    every = int(os.environ['SLIME_SFT_TEST_INTERVAL'])
    method = 'lora' if args.lora_rank else 'delta'
    queue = first_folder.parent / 'simpleqa-9b-lora-lit-20261118'
    for k in range(start, end):
        folder = first_folder.parent / f'{prefix}-round{k}'
        folder.mkdir(exist_ok=True)
        assert not (folder / 'test_nll.jsonl').exists(), f'Refuse to overwrite partial/completed round: {folder}'
        if k > start:
            transition = ray.get(actor.merge_and_reset.remote())
            assert transition['pid'] == identity['pid']
            transition.update(ray.get(actor.verify_export.remote(base)))
            write(folder / 'resident_transition.json', transition)
            ray.get(actor.set_round_output.remote(str(folder), base))
            ray.get(rollout.begin_resident_sft_round.remote(
                str(data_root / f'round{k}' / 'train.jsonl'), str(folder), str(folder / 'hf.megatron')
            ))
        os.environ['SLIME_RUN_DIR'] = str(folder)
        write(folder / 'resident_process.json', {**identity, 'driver_pid': os.getpid(), 'round': k})
        write(folder / 'launch.json', dict(seed=42, coordinate_seed=42 if method == 'delta' else None,
            lora_init_seed=42 if method == 'lora' else None, base=base, method=method, lr=args.lr,
            batch=args.rollout_batch_size, examples=args.num_rollout * args.rollout_batch_size,
            resident=True, data=str(data_root / f'round{k}')))
        write(queue / f'{method}-status.json', dict(phase='training', round=k, resident=True,
            run=folder.name, actor_pid=identity['pid'], utc=datetime.now(timezone.utc).isoformat()))
        group.sft_test_nll(0, test_refs)
        for step in range(args.num_rollout):
            batch = ray.get(rollout.generate.remote(step))
            ray.get(group.async_train(step, batch))
            if (step + 1) % every == 0 or step == args.num_rollout - 1:
                group.sft_test_nll((step + 1) * args.rollout_batch_size, test_refs)
            ray.get(rollout.cleanup_rollout_data.remote(step))
            group.clear_memory()
            group.update_weights()
        group.save_model(args.num_rollout - 1, force_sync=True)
        ray.get(rollout.save.remote(args.num_rollout - 1))
        compact.complete_frozen_assets(folder, base)
        write(folder / 'training_complete.json', dict(base=base, round=k, adapter_only=True,
            resident=True, utc=datetime.now(timezone.utc).isoformat()))
        base = str(folder / 'hf')
    # A one-round handoff has no natural boundary. Validate its merge/reset too,
    # after saving all results, so both methods exercise the resident transition.
    if end - start == 1:
        transition = ray.get(actor.merge_and_reset.remote())
        transition.update(ray.get(actor.verify_export.remote(base)))
        write(folder / 'resident_final_validation.json', transition)
    ray.get(rollout.dispose.remote())
    finish_tracking(args)
    ray.shutdown()


if __name__ == '__main__':
    train(parse_args())

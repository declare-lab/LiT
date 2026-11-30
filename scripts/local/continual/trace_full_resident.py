"""Full-parameter TRACE with resident weights and fresh Adam at each task boundary."""
import copy
import dataclasses
import gc
import os
from pathlib import Path
import random
import time

import numpy as np
import torch

from scripts.local.continual.trace_resident_train import TraceResidentActor, main
from slime.utils.arguments import parse_args


class FullTraceResidentActor(TraceResidentActor):
    def capture_round_initialization(self):
        a = self.args
        assert a.debug_train_only and a.loss_type == 'sft_loss'
        assert not a.offload_train and not a.use_critic
        assert not a.lora_rank and not a.delta_rl_density
        assert torch.distributed.get_world_size() == int(os.environ['SLIME_RESIDENT_DP'])
        assert a.tensor_model_parallel_size == a.pipeline_model_parallel_size == a.context_parallel_size == 1
        assert a.seed == 42 and a.hidden_dropout == a.attention_dropout == 0
        assert a.lr_decay_style == 'constant' and not a.use_stateless_adam
        assert not a.overlap_param_gather and not a.use_precision_aware_optimizer
        parameters = [p for chunk in self.model for p in chunk.parameters()]
        assert all(p.requires_grad for p in parameters)
        count = sum(p.numel() for p in parameters)
        assert count == int(os.environ['TRACE_EXPECTED_PARAMS']), count
        self._cpu_rng = torch.get_rng_state()
        self._cuda_rng = torch.cuda.get_rng_state()
        self._python_rng = random.getstate()
        self._numpy_rng = np.random.get_state()
        from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
        self._tracker_rng = copy.deepcopy(get_cuda_rng_tracker().get_states())
        return dict(pid=os.getpid(), trainable_parameters=count,
                    rank=torch.distributed.get_rank(), world_size=torch.distributed.get_world_size())

    @torch.no_grad()
    def merge_and_reset(self):
        # Full FT carries every trained weight forward. Only Adam and RNG reset,
        # matching a fresh per-task optimizer loaded from the preceding HF model.
        started = time.monotonic()
        from megatron.core.optimizer import OptimizerConfig, get_megatron_optimizer
        from slime.backends.megatron_utils.model import get_optimizer_param_scheduler
        self.optimizer.zero_grad()
        for chunk in self.model:
            chunk.zero_grad_buffer()
        del self.opt_param_scheduler, self.optimizer
        gc.collect()
        config = OptimizerConfig(**{f.name: getattr(self.args, f.name)
            for f in dataclasses.fields(OptimizerConfig) if hasattr(self.args, f.name)})
        config.timers = None
        self.optimizer = get_megatron_optimizer(config=config, model_chunks=self.model,
            use_gloo_process_groups=self.args.enable_gloo_process_groups)
        self.opt_param_scheduler = get_optimizer_param_scheduler(self.args, self.optimizer)
        self.optimizer.reload_model_params()
        for opt in getattr(self.optimizer, 'chained_optimizers', [self.optimizer]):
            assert opt.optimizer is None or not opt.optimizer.state
        assert self.opt_param_scheduler.num_steps == 0
        torch.set_rng_state(self._cpu_rng)
        torch.cuda.set_rng_state(self._cuda_rng)
        random.setstate(self._python_rng)
        np.random.set_state(self._numpy_rng)
        from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
        get_cuda_rng_tracker().set_states(copy.deepcopy(self._tracker_rng))
        self.weights_backuper.backup('actor')
        return dict(pid=os.getpid(), merged_tensors=0, fresh_optimizer=True,
                    full_weights_retained=True, merge_reset_seconds=time.monotonic()-started)

    def save_model(self, rollout_id, force_sync=False):
        # The round boundary uses a fresh optimizer, so HF weights suffice.
        # Avoid duplicate full Megatron weights and unused Adam snapshots.
        from slime.backends.megatron_utils.hf_checkpoint_saver import save_hf_model_to_path
        assert not self.args.offload_train and self.args.save_hf
        save_hf_model_to_path(self.args, Path(self.args.save_hf), self.model)


if __name__ == '__main__':
    main(parse_args(), actor_cls=FullTraceResidentActor, adapter_only=False)

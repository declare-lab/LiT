"""Vary only the fixed LiT support; training/data/rollout seeds remain 42."""
import copy
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import torch
from safetensors.torch import save_file

from scripts.local.continual.resident_sft import write
from scripts.local.trace_persistent_sweep.train import TraceResidentActor, main
from slime.backends.megatron_utils.update_weight.common import named_params_and_buffers
from slime.utils.arguments import parse_args


class SupportSeedActor(TraceResidentActor):
    def capture_round_initialization(self):
        """Same persistent protocol, with an explicit independently chosen support seed."""
        a = self.args
        seq = Path(os.environ['TRACE_SEQUENCE'])
        plan = json.loads((seq / 'plan.json').read_text())
        assert a.debug_train_only and a.loss_type == 'sft_loss'
        assert not a.offload_train and not a.use_critic and not a.lora_rank
        assert torch.distributed.get_world_size() == plan['data_parallel_size'] == 4
        assert a.tensor_model_parallel_size == a.pipeline_model_parallel_size == a.context_parallel_size == 1
        assert a.seed == a.rollout_seed == plan['seed'] == plan['eval_seed'] == 42
        assert a.delta_rl_random_seed == plan['coordinate_seed']
        assert 43 <= a.delta_rl_random_seed <= 48
        assert a.delta_rl_selection == 'random' and a.delta_rl_execution == 'merged'
        assert not a.delta_rl_fp8_base
        assert a.lr == float(plan['lr']) == 1e-3
        assert a.hidden_dropout == a.attention_dropout == 0
        assert a.lr_decay_style == 'constant' and not a.use_stateless_adam
        assert not a.overlap_param_gather and not a.use_precision_aware_optimizer
        self._initial_adapter = {
            n: p.detach().clone() for n, p in named_params_and_buffers(a, self.model) if p.requires_grad
        }
        assert sum(t.numel() for t in self._initial_adapter.values()) == 2727936
        assert all(torch.count_nonzero(t).item() == 0 for t in self._initial_adapter.values())
        self._cpu_rng = torch.get_rng_state()
        self._cuda_rng = torch.cuda.get_rng_state()
        self._python_rng = random.getstate()
        self._numpy_rng = np.random.get_state()
        from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
        self._tracker_rng = copy.deepcopy(get_cuda_rng_tracker().get_states())
        self._fixed_signature = self.signature()
        self._original_base = a.hf_checkpoint
        reset = self.reset_optimizer_only()
        baseline = json.loads(Path(plan['reference_sequence'], 'initialization_audit.json').read_text())
        baseline_hash = baseline['ranks'][0]['optimizer_reset_preflight']['support_sha256']
        assert reset['support_sha256'] != baseline_hash, 'Support unexpectedly matches seed42'
        rank = torch.distributed.get_rank()
        if rank == 0:
            support = {}
            for chunk_id, chunk in enumerate(self.model):
                for name, module in chunk.named_modules():
                    adapter = getattr(module, 'delta_rl', None)
                    if adapter is not None:
                        support[f'{chunk_id}/{name}'] = adapter.linear_indices.detach().cpu().clone()
            assert sum(t.numel() for t in support.values()) == 2727936
            save_file(support, str(seq / 'initial_support.safetensors'))
            # Global RNG states must be independent of the private support-selection RNG.
            write(seq / 'initial_rng_audit.json', dict(
                cpu_sha256=hashlib.sha256(self._cpu_rng.numpy().tobytes()).hexdigest(),
                cuda_sha256=hashlib.sha256(self._cuda_rng.cpu().numpy().tobytes()).hexdigest(),
                python_sha256=hashlib.sha256(repr(self._python_rng).encode()).hexdigest(),
                numpy_sha256=hashlib.sha256(repr(self._numpy_rng).encode()).hexdigest(),
            ))
        return dict(pid=os.getpid(), rank=rank, world_size=4,
                    adapter_tensors=len(self._initial_adapter), trainable_parameters=2727936,
                    training_seed=a.seed, coordinate_seed=a.delta_rl_random_seed,
                    baseline42_support_sha256=baseline_hash, differs_from_seed42=True,
                    optimizer_reset_preflight=reset)


if __name__ == '__main__':
    args = parse_args()
    if os.environ.get('TRACE_SUPPORT_PREFLIGHT_ONLY') == '1':
        plan = json.loads(Path(os.environ['TRACE_SEQUENCE'], 'plan.json').read_text())
        assert args.seed == args.rollout_seed == 42
        assert args.delta_rl_random_seed == plan['coordinate_seed']
        assert args.lr == float(plan['lr']) == 1e-3
        assert args.delta_rl_selection == 'random' and args.delta_rl_execution == 'merged'
        assert args.actor_num_gpus_per_node == 4 and args.global_batch_size == 128
        assert args.save_adapter_only and args.bf16 and args.debug_train_only
        write(Path(os.environ['TRACE_SEQUENCE']) / 'cli_preflight.json', {
            k: getattr(args, k) for k in ['seed', 'rollout_seed', 'delta_rl_random_seed', 'lr',
                'global_batch_size', 'actor_num_gpus_per_node', 'delta_rl_density',
                'delta_rl_selection', 'delta_rl_execution', 'rollout_function_path']
        })
    else:
        main(args, actor_cls=SupportSeedActor)

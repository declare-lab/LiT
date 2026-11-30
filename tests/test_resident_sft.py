"""Resident adapter transitions must match a saved merge + fresh adapter/Adam.

Small CPU tests exercise real LoRA/Delta merge arithmetic. Megatron's distributed
optimizer construction is exercised by the live single-GPU transition check.
"""
import copy
import json
from argparse import Namespace
import random
from unittest.mock import Mock

import numpy as np
import pytest
import torch
from torch import nn

from scripts.local.continual import resident_sft as resident
from slime.backends.megatron_utils.lora import CanonicalLoRA, _specs, merge_lora_weight
from slime.backends.megatron_utils.delta_rl import FixedSparseDelta, sync_merged_delta_rl_weights


class CPUOptimizer:
    def __init__(self, params):
        self.optimizer = torch.optim.Adam([p for p in params if p.requires_grad], lr=0.003)

    def zero_grad(self):
        self.optimizer.zero_grad()

    def reload_model_params(self):
        pass


@pytest.mark.parametrize('kind', ['lora_qkv', 'lora_fc1', 'delta'])
def test_boundary_matches_cold_merge_and_next_adam_step(monkeypatch, kind):
    torch.manual_seed(42)
    args = Namespace(lora_rank=0 if kind == 'delta' else 1, lora_alpha=32,
        delta_rl_density=0.1 if kind == 'delta' else 0, delta_rl_execution='merged',
        enable_gloo_process_groups=True, hidden_size=12, kv_channels=4,
        num_attention_heads=4, num_query_groups=2, ffn_hidden_size=20,
        lora_target_modules=['q_proj', 'k_proj', 'v_proj', 'gate_proj', 'up_proj'],
        lora_resolved_ranks={f'model.layers.0.{part}.{name}': 1
            for part, names in [('self_attn', ['q_proj', 'k_proj', 'v_proj']), ('mlp', ['gate_proj', 'up_proj'])]
            for name in names})
    name = 'mlp.linear_fc1' if kind == 'lora_fc1' else 'self_attention.linear_qkv'
    prefix = 'module.module.decoder.layers.0.' + name
    size = 40 if kind == 'lora_fc1' else 32
    model = nn.Module()
    model.weight = nn.Parameter(torch.randn(size, 12, dtype=torch.bfloat16), requires_grad=False)
    model.zero_grad_buffer = lambda: None
    if kind == 'delta':
        model.delta_rl = FixedSparseDelta(12, size, 7, dtype=torch.bfloat16, execution='merged')
        model.delta_rl.linear_indices.copy_(torch.tensor([1, 9, 13, 27, 46, 100, 210], dtype=torch.int32))
        model.delta_rl.base_values.copy_(model.weight.flatten()[model.delta_rl.linear_indices.long()])
        model.delta_rl.ready = True
        support_object = model.delta_rl.linear_indices
    else:
        model.lora = CanonicalLoRA(12, size, _specs(args, prefix), dtype=torch.bfloat16)
    initial = {f'{prefix}.{n}': p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    actor = object.__new__(resident.ResidentSFTActor)
    actor.model, actor.args, actor._initial_adapter = [model], args, initial
    actor.optimizer = CPUOptimizer(model.parameters())
    actor.opt_param_scheduler = Namespace(num_steps=10240)
    # Give the old optimizer moments and nonzero adapters; retaining them would
    # make the next Adam step disagree with a genuine cold start.
    for p in model.parameters():
        if p.requires_grad:
            p.grad = torch.full_like(p, 0.125)
    actor.optimizer.optimizer.step()
    assert actor.optimizer.optimizer.state
    weights = {f'{prefix}.{n}': p for n, p in model.named_parameters()}
    if kind == 'delta':
        sync_merged_delta_rl_weights(args, [model])
        expected_base = model.weight.detach().clone()
    else:
        expected_base = merge_lora_weight(args, prefix + '.weight', model.weight, weights)
    expected = copy.deepcopy(model)
    expected.weight.data.copy_(expected_base)
    for n, p in expected.named_parameters():
        if p.requires_grad:
            p.data.copy_(initial[f'{prefix}.{n}'])
    fresh = CPUOptimizer(expected.parameters())
    monkeypatch.setattr(resident, 'named_params_and_buffers', lambda a, m: iter(weights.items()))
    import megatron.core.optimizer as optim
    import slime.backends.megatron_utils.model as backend
    monkeypatch.setattr(optim, 'get_megatron_optimizer', lambda **kw: CPUOptimizer(model.parameters()))
    monkeypatch.setattr(backend, 'get_optimizer_param_scheduler', lambda *a: Namespace(num_steps=0))
    monkeypatch.setattr(torch.cuda, 'set_rng_state', lambda *a: None)
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
    actor._tracker_rng = copy.deepcopy(get_cuda_rng_tracker().get_states())
    actor._cpu_rng, actor._cuda_rng = torch.get_rng_state(), None
    actor._python_rng, actor._numpy_rng = random.getstate(), np.random.get_state()
    actor.weights_backuper = Mock()
    result = actor.merge_and_reset()
    assert result['merged_tensors'] == 1
    assert torch.equal(model.weight, expected_base)
    assert not actor.optimizer.optimizer.state
    if kind == 'delta':
        assert model.delta_rl.linear_indices is support_object
        assert torch.equal(model.delta_rl.base_values, expected_base.flatten()[support_object.long()])
    for (_, actual), (_, cold) in zip(model.named_parameters(), expected.named_parameters(), strict=True):
        assert torch.equal(actual, cold)
        if actual.requires_grad:
            actual.grad = torch.full_like(actual, -0.25)
            cold.grad = actual.grad.clone()
    actor.optimizer.optimizer.step()
    fresh.optimizer.step()
    for actual, cold in zip(model.parameters(), expected.parameters(), strict=True):
        assert torch.equal(actual, cold)


def test_switching_task_rebuilds_nll_cache(tmp_path, monkeypatch):
    """TRACE changes test files each round; stale references would score the old task."""
    from slime.ray.rollout import RolloutManager
    from scripts.local.continual import raw_sft_rollout
    impl = RolloutManager.__ray_metadata__.modified_class
    actor = Namespace(args=Namespace(rollout_function_path='scripts.local.continual.raw_sft_rollout.generate_rollout'))
    actor._convert_samples_to_train_data = lambda samples: [s.prompt for s in samples]
    actor._split_train_data_by_dp = lambda data: data
    calls = []
    monkeypatch.setattr(raw_sft_rollout, 'tokenize_samples', lambda args, samples: calls.append(len(samples)))
    paths = []
    for task in ['task A', 'task B']:
        p = tmp_path / f'{task}.jsonl'
        p.write_text(json.dumps({'messages': [{'role': 'user', 'content': task}]}) + '\n')
        paths.append(str(p))
    first = impl.sft_test_data(actor, paths[0])
    assert impl.sft_test_data(actor, paths[0]) is first
    second = impl.sft_test_data(actor, paths[1])
    assert first[0][0]['content'] == 'task A'
    assert second[0][0]['content'] == 'task B'
    assert calls == [1, 1]


def test_full_boundary_retains_learned_weights_and_matches_fresh_adam(monkeypatch):
    from scripts.local.continual.trace_full_resident import FullTraceResidentActor
    torch.manual_seed(42)
    model = nn.Linear(6, 4, bias=False, dtype=torch.bfloat16)
    model.zero_grad_buffer = lambda: None
    actor = object.__new__(FullTraceResidentActor)
    actor.model = [model]
    actor.args = Namespace(enable_gloo_process_groups=True)
    actor.optimizer = CPUOptimizer(model.parameters())
    actor.opt_param_scheduler = Namespace(num_steps=1024)
    model.weight.grad = torch.full_like(model.weight, 0.125)
    actor.optimizer.optimizer.step()
    assert actor.optimizer.optimizer.state
    learned = model.weight.detach().clone()
    expected = copy.deepcopy(model)
    fresh = CPUOptimizer(expected.parameters())
    import megatron.core.optimizer as optim
    import slime.backends.megatron_utils.model as backend
    monkeypatch.setattr(optim, 'get_megatron_optimizer', lambda **kw: CPUOptimizer(model.parameters()))
    monkeypatch.setattr(backend, 'get_optimizer_param_scheduler', lambda *a: Namespace(num_steps=0))
    monkeypatch.setattr(torch.cuda, 'set_rng_state', lambda *a: None)
    from megatron.core.tensor_parallel.random import get_cuda_rng_tracker
    actor._tracker_rng = copy.deepcopy(get_cuda_rng_tracker().get_states())
    actor._cpu_rng, actor._cuda_rng = torch.get_rng_state(), None
    actor._python_rng, actor._numpy_rng = random.getstate(), np.random.get_state()
    actor.weights_backuper = Mock()
    result = actor.merge_and_reset()
    assert result['full_weights_retained'] and result['fresh_optimizer']
    assert torch.equal(model.weight, learned)
    assert not actor.optimizer.optimizer.state
    model.weight.grad = torch.full_like(model.weight, -0.25)
    expected.weight.grad = model.weight.grad.clone()
    actor.optimizer.optimizer.step()
    fresh.optimizer.step()
    assert torch.equal(model.weight, expected.weight)

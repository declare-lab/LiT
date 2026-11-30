"""Isolated replay of one Py150 stage, preserving native adapters and DP4 training."""
import hashlib
import json
import os
from pathlib import Path
import time

import ray
import torch
from safetensors.torch import load_file, save_file

from scripts.local.continual.resident_sft import write
from scripts.local.trace_persistent_sweep.train import TraceResidentActor
from slime.backends.megatron_utils.update_weight.common import named_params_and_buffers
from slime.observability.logging_utils import configure_logger, init_tracking, finish_tracking
from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args

POINTS = {1, 50, 100, 150, 195}


class GeometryActor(TraceResidentActor):
    @torch.no_grad()
    def restore_geometry(self):
        out = Path(os.environ['GEOMETRY_OUT'])
        plan = json.loads((out / 'plan.json').read_text())
        self.capture_round_initialization()
        weights = dict(named_params_and_buffers(self.args, self.model))
        source = Path(plan['source_native'])
        consumed = set()
        if self.args.lora_rank:
            from slime.backends.megatron_utils.lora import _specs, hf_rows
            saved = load_file(str(source / 'adapter/adapter_model.safetensors'))
            for name in weights:
                if not name.endswith('.weight'):
                    continue
                prefix = name.removesuffix('.weight')
                for target, indices, rank, alpha, hf in _specs(self.args, prefix):
                    key = f'{prefix}.lora.adapters.{target}'
                    ak, bk = f'base_model.model.{hf}.lora_A.weight', f'base_model.model.{hf}.lora_B.weight'
                    weights[key + '.A'].copy_(saved[ak])
                    weights[key + '.B'].copy_(saved[bk][hf_rows(indices).argsort()])
                    assert torch.equal(weights[key + '.A'].cpu(), saved[ak])
                    assert torch.equal(weights[key + '.B'].cpu()[hf_rows(indices)], saved[bk])
                    consumed.update([ak, bk])
            assert consumed == set(saved)
        else:
            from slime.backends.megatron_utils.delta_rl import sync_merged_delta_rl_weights
            saved = load_file(str(source / 'delta_rl.safetensors'))
            assert set(saved) == {n for n in weights if '.delta_rl.' in n}
            for name, value in saved.items():
                if name.endswith('.values'):
                    weights[name].copy_(value)
                else:
                    assert torch.equal(weights[name].cpu(), value), name
                consumed.add(name)
            sync_merged_delta_rl_weights(self.args, self.model)
        reset = self.reset_optimizer_only()
        expected = json.loads(Path(plan['historical_next_round'], 'resident_transition.json').read_text())['ranks'][0]
        for key in ['parameters_sha256', 'support_sha256', 'delta_base_sha256']:
            if key in expected:
                assert reset[key] == expected[key], (key, reset[key], expected[key])
        assert sum(p.numel() for p in weights.values() if p.requires_grad) == 2727936
        self.geometry_out = out
        self.geometry_calls = 0
        # Capture precisely around the routine that performs one optimizer update.
        import slime.backends.megatron_utils.model as training
        original = training.train_one_step
        def wrapped(*args, **kwargs):
            step = int(args[1]) + 1
            assert int(args[2]) == 0, 'Expected exactly one optimizer step per rollout'
            self.geometry_calls += 1
            if step in POINTS:
                self.snapshot(step, 'before')
            result = original(*args, **kwargs)
            if step in POINTS:
                self.snapshot(step, 'after')
            return result
        training.train_one_step = wrapped
        self.snapshot(0, 'initial')
        return dict(reset=reset, native=str(source), tensors_verified=len(consumed),
                    matched_historical_boundary=True, parameters=2727936)

    @torch.no_grad()
    def snapshot(self, step, side):
        if torch.distributed.get_rank() != 0:
            return
        from slime.backends.megatron_utils.lora import _specs, hf_rows
        from slime.backends.megatron_utils.delta_rl import projection_specs
        tensors = {}
        if self.args.lora_rank:
            weights = dict(named_params_and_buffers(self.args, self.model))
            for name in weights:
                if not name.endswith('.weight'):
                    continue
                prefix = name.removesuffix('.weight')
                for target, indices, rank, alpha, hf in _specs(self.args, prefix):
                    key = f'{prefix}.lora.adapters.{target}'
                    tensors[hf + '.A'] = weights[key + '.A'].detach().float().cpu().contiguous()
                    tensors[hf + '.B'] = weights[key + '.B'].detach().float().cpu()[hf_rows(indices)].contiguous()
        else:
            for chunk in self.model:
                for name, module in chunk.named_modules():
                    adapter = getattr(module, 'delta_rl', None)
                    if adapter is None:
                        continue
                    idx = adapter.linear_indices.long().cpu()
                    values = adapter.values.detach().float().cpu()
                    base = adapter.base_values.detach().float().cpu()
                    for target, rows, hf in projection_specs(self.args, name):
                        lookup = torch.full((adapter.n_out,), -1, dtype=torch.long)
                        lookup[rows] = torch.arange(len(rows))
                        mapped = lookup[idx // adapter.n_in]
                        selected = mapped >= 0
                        tensors[hf + '.idx'] = (mapped[selected] * adapter.n_in + idx[selected] % adapter.n_in).contiguous()
                        tensors[hf + '.v'] = values[selected].contiguous()
                        tensors[hf + '.base'] = base[selected].contiguous()
        dest = self.geometry_out / 'snapshots'
        dest.mkdir(exist_ok=True)
        path = dest / f'{step:03d}_{side}.safetensors'
        assert not path.exists(), path
        save_file(tensors, path)
        write(path.with_suffix('.json'), dict(step=step, side=side, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
              signature={k:v for k,v in self.signature().items() if k!='parameter_ids'}))

    def geometry_finished(self):
        assert self.geometry_calls == 195
        return dict(optimizer_steps=self.geometry_calls, signature=self.signature())


def main(args):
    configure_logger()
    out = Path(os.environ['GEOMETRY_OUT'])
    pgs = create_placement_groups(args)
    init_tracking(args)
    rollout, _ = create_rollout_manager(args, pgs['rollout'])
    group, critic = create_training_models(args, pgs, rollout, actor_cls=GeometryActor)
    assert critic is None and len(group._actor_handlers) == 4
    audits = ray.get([a.restore_geometry.remote() for a in group._actor_handlers])
    write(out/'restore_audit.json', dict(ranks=audits))
    # The historical transition constructs a fresh data source for round3.
    ray.get(rollout.begin_resident_sft_round.remote(args.prompt_data, str(out), args.save))
    started = time.monotonic()
    for step in range(195):
        batch = ray.get(rollout.generate.remote(step))
        ray.get(group.async_train(step, batch))
        ray.get(rollout.cleanup_rollout_data.remote(step))
        group.clear_memory()
        group.update_weights()
        write(out/'progress.json', dict(step=step+1, total=195, seconds=time.monotonic()-started))
    audits = ray.get([a.geometry_finished.remote() for a in group._actor_handlers])
    write(out/'complete.json', dict(ranks=audits, updates=195, seconds=time.monotonic()-started))
    ray.get(rollout.dispose.remote())
    finish_tracking(args)
    ray.shutdown()


if __name__ == '__main__':
    # Importable actor identity avoids serializing torch decorator closures by value.
    from scripts.local.tools.trace_geometry_train import main as run_main
    run_main(parse_args())

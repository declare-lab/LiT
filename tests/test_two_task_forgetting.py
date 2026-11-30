"""Check experiment-critical SimpleQA->TRACE finite-stream, retention-NLL and checkpoint semantics."""
import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from scripts.local.trace_pipeline import forget_rollout as rollout
from scripts.local.trace_pipeline.common import checkpoints, exact_answer
from scripts.local.trace_pipeline.forget_evaluate import apply_snapshot


def test_exact_answer_normalization():
    assert exact_answer('The Eiffel Tower!') == 'eiffel tower'
    assert exact_answer('  An   Apple,  a Day. ') == 'apple day'


def test_forget_launcher_uses_migrated_rollout_path():
    launcher = Path(__file__).resolve().parents[1] / 'scripts/local/trace_pipeline/forget_launcher.sh'
    text = launcher.read_text()
    assert 'scripts.local.trace_pipeline.forget_rollout.generate_rollout' in text
    assert 'two_task_forgetting' not in text


def test_retention_nll_dispatches_all_dp_shards():
    # Execute the actual nested dispatch without loading Megatron/CUDA actors.
    path = Path(__file__).resolve().parents[1] / 'scripts/local/trace_pipeline/forget_train.py'
    tree = ast.parse(path.read_text())
    main = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'main')
    native = next(n for n in main.body if isinstance(n, ast.FunctionDef) and n.name == 'native_nll')
    refs = [object() for _ in range(4)]
    calls = []

    def collective(method, received):
        assert method == 'retention_nll' and received is refs
        calls.append(received)
        return [dict(content_nll=2.5)] * 4

    namespace = dict(collective=collective, test_refs=refs)
    exec(compile(ast.Module(body=[native], type_ignores=[]), str(path), 'exec'), namespace)
    assert namespace['native_nll']() == dict(content_nll=2.5)
    assert len(calls) == 1


def test_exact_checkpoint_and_finite_tail(tmp_path, monkeypatch):
    assert checkpoints(27900)[-2:] == [27000, 27900]
    assert len(checkpoints(27900)) == 29  # includes after-A zero
    monkeypatch.setenv('FORGET_SEQUENCE', str(tmp_path))
    monkeypatch.setattr(rollout, 'tokenize_samples', lambda args, samples: None)

    class Source:
        sample_offset = 0
        epoch_id = 0

        def __len__(self):
            return 102

        def get_samples(self, n):
            assert self.sample_offset + n <= len(self)
            result = [[SimpleNamespace(index=i, remove_sample=False)] for i in range(self.sample_offset, self.sample_offset + n)]
            self.sample_offset += n
            return result

    args = SimpleNamespace(rollout_shuffle=False, prompt_data='B/train.jsonl')
    source = Source()
    assert len(rollout.generate_rollout(args, 0, source)) == 100
    tail = rollout.generate_rollout(args, 1, source)
    assert source.sample_offset == 102 and len(tail) == 4
    assert sum(not g[0].remove_sample for g in tail) == 2
    assert len({g[0].index for g in tail}) == 4
    with pytest.raises(AssertionError, match='exhausted'):
        rollout.generate_rollout(args, 2, source)


def test_lora_snapshots_replace_cumulative_update(tmp_path):
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
    initial = model.proj.weight.detach().clone()
    original = {}
    a = torch.tensor([[.1, .2, .3, .4]])
    for k in [1, 2]:
        snap = tmp_path / str(k)
        path = snap / 'native/iter_0000001/adapter'
        path.mkdir(parents=True)
        b = torch.full((3, 1), .1 * k)
        save_file({'base_model.model.proj.lora_A.weight': a, 'base_model.model.proj.lora_B.weight': b}, str(path / 'adapter_model.safetensors'))
        (path / 'adapter_config.json').write_text(json.dumps(dict(r=1, lora_alpha=2)))
        apply_snapshot(model, snap, 'lora', original)
        assert torch.equal(model.proj.weight, (initial.float() + 2 * b @ a).bfloat16())


def test_delta_snapshots_preserve_base_and_fixed_support(tmp_path):
    model = torch.nn.Module()
    model.proj = torch.nn.Linear(4, 3, bias=False, dtype=torch.bfloat16)
    initial = model.proj.weight.detach().clone()
    original = {}
    ids = torch.tensor([1, 8])
    for k in [1, 2]:
        snap = tmp_path / str(k)
        snap.mkdir()
        values = torch.tensor([.1 * k, -.2 * k])
        torch.save({'proj.weight': dict(indices=ids, values=values, base_values=initial.flatten()[ids], shape=(3, 4))}, snap / 'canonical_delta.pt')
        apply_snapshot(model, snap, 'delta', original)
        expected = initial.clone()
        expected.flatten()[ids] = (initial.flatten()[ids].float() + values).bfloat16()
        assert torch.equal(model.proj.weight, expected)

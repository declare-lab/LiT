import json

import pytest
import torch

from scripts.local.trace_persistent_sweep.support_seed_queue import summarize
from slime.utils.delta_rl_selection import random_indices


def test_support_seeds_change_coordinates_without_changing_global_rng():
    torch.manual_seed(42)
    state = torch.get_rng_state().clone()
    supports = [random_indices(10007, 200, seed, 'model.layers.0.self_attn.q_proj', device='cpu')
                for seed in range(42, 49)]
    assert torch.equal(state, torch.get_rng_state())
    assert len({tuple(x.tolist()) for x in supports}) == 7
    for x in supports:
        assert len(x) == 200 and bool(torch.all(x[1:] > x[:-1]))
    assert torch.equal(supports[1], random_indices(10007, 200, 43, 'model.layers.0.self_attn.q_proj', device='cpu'))


def test_summary_includes_reused_seed42_and_rejects_identical_support(tmp_path):
    groups = []
    for seed, value in [(42, 10.), (43, 20.), (44, 30.)]:
        seq = tmp_path / str(seed)
        (seq / 'eval/round7').mkdir(parents=True)
        (seq / 'eval/round7/complete.json').write_text('{}')
        (seq / 'eval/scores.json').write_text(json.dumps(dict(R={'7': {'task': value}}, OP={'7': value}, BWT={'7': -value})))
        (seq / 'initialization_audit.json').write_text(json.dumps(dict(ranks=[dict(
            optimizer_reset_preflight=dict(support_sha256=str(seed)))])))
        if seed != 42:
            groups.append(dict(coordinate_seed=seed, sequence=str(seq)))
    (tmp_path / 'plan.json').write_text(json.dumps(dict(reference_sequence=str(tmp_path / '42'), groups=groups, tasks=['task'])))
    rows = summarize(tmp_path)
    assert len(rows) == 3 and rows[0]['reused'] is True
    result = json.loads((tmp_path / 'summary.json').read_text())
    assert result['metrics']['OP'] == dict(mean=20., std=10., min=10., max=30.)
    (tmp_path / '44/initialization_audit.json').write_text((tmp_path / '43/initialization_audit.json').read_text())
    with pytest.raises(AssertionError, match='identical coordinates'):
        summarize(tmp_path)

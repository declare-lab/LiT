import json

import pytest
import torch
from safetensors.torch import load_file, save_file

from scripts.local.tools import trace_compact_checkpoints as compact


@pytest.mark.parametrize('method', ['delta', 'lora'])
def test_mixed_dtype_export_restores_exactly_and_checks_original_base(tmp_path, method):
    name = 'model.language_model.layers.0.linear_attn.A_log'
    weight = 'model.language_model.layers.0.mlp.up_proj.weight'
    base = tmp_path / 'base'
    base.mkdir()
    originals = {name: torch.tensor([1.001, 2.003]), weight: torch.zeros(2, 2, dtype=torch.bfloat16)}
    save_file(originals, base / 'model.safetensors')
    run = tmp_path / 'round0'
    (run / 'hf').mkdir(parents=True)
    target = {name: originals[name].bfloat16(), weight: originals[weight].clone()}
    target[name][1] = 3  # Exercise sparse corrections after the dtype conversion.
    target[weight][0, 1] = 1
    save_file(target, run / 'hf/model.safetensors')
    if method == 'delta':
        compact.pack_delta(run, base)
    else:
        adapter = run / 'hf.megatron/iter_0000001/adapter'
        adapter.mkdir(parents=True)
        prefix = 'base_model.model.model.layers.0.mlp.up_proj'
        save_file({prefix + '.lora_A.weight': torch.tensor([[0., 1.]]),
                   prefix + '.lora_B.weight': torch.tensor([[1.], [0.]])}, adapter / 'adapter_model.safetensors')
        (adapter / 'adapter_config.json').write_text(json.dumps({
            'base_model_name_or_path': str(base), 'r': 1, 'lora_alpha': 1}))
        compact.pack(run)
    # Remove the full output: restoration must depend only on the compact pack.
    (run / 'hf/model.safetensors').unlink()
    restored = tmp_path / 'restored'
    compact.verify(run, restored)
    actual = load_file(restored / 'model.safetensors')
    for key, expected in target.items():
        assert actual[key].dtype == expected.dtype
        assert actual[key].shape == expected.shape
        assert compact.sha_tensor(actual[key]) == compact.sha_tensor(expected)
    # Change FP32 bits without changing their rounded BF16 value. This must
    # still fail lineage verification, which hashes the base BEFORE casting.
    originals[name][0] += 0.0001
    save_file(originals, base / 'model.safetensors')
    with pytest.raises(ValueError, match='base tensor mismatch|Base tensor mismatch'):
        compact.verify(run)


def test_unexpected_dtype_and_shape_changes_still_fail():
    with pytest.raises(ValueError, match='Unaudited base dtype'):
        compact.export_base(torch.zeros(2), torch.zeros(2, dtype=torch.bfloat16), 'model.other.weight', {})
    with pytest.raises(ValueError, match='Base shape mismatch'):
        compact.export_base(torch.zeros(2), torch.zeros(3), 'model.other.weight', {})

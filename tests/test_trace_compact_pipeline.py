import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file, load_file

from scripts.local.tools import trace_compact_checkpoints as c
from scripts.local.continual.trace_union_queue import eligible_gpus, name, GRID
from slime.backends.megatron_utils.adapter_checkpoint import validate_adapter_only


def base_model(tmp_path, tensors):
    p = tmp_path / 'base'
    p.mkdir()
    save_file(tensors, p / 'model.safetensors')
    (p / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {n:'model.safetensors' for n in tensors}}))
    return p


def export(tmp_path, name, tensors):
    p = tmp_path / name
    hf = p / 'hf'
    hf.mkdir(parents=True)
    save_file(tensors, hf / 'model.safetensors')
    (hf / 'config.json').write_text('{}')
    (hf / 'model.safetensors.index.json').write_text(json.dumps({'weight_map': {n:'model.safetensors' for n in tensors}}))
    return p


def test_hybrid_lora_float32_and_compact_ancestor(tmp_path):
    n = 'model.language_model.layers.0.linear_attn.in_proj_qkv.weight'
    norm = 'model.language_model.norm.weight'
    tensors = {n:torch.randn(16,32).bfloat16(), norm:torch.ones(32)}
    base = base_model(tmp_path,tensors)
    ad = {'base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight':torch.randn(1,32).bfloat16(),
          'base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight':torch.randn(16,1).bfloat16()}
    cfg = {'r':1,'lora_alpha':32,'base_model_name_or_path':str(base)}
    expected = {n:c.lora_merge(tensors[n],n,ad,cfg), norm:tensors[norm]+.001}
    run = export(tmp_path,'lora',expected)
    adapter = run/'hf.megatron/iter_0000001/adapter'
    adapter.mkdir(parents=True)
    save_file(ad,adapter/'adapter_model.safetensors')
    (adapter/'adapter_config.json').write_text(json.dumps(cfg))
    result=c.pack(run)
    assert result['corrections']==32
    (run/'hf/model.safetensors').unlink()
    c.verify(run,run/'hf')
    for key,t in load_file(run/'hf/model.safetensors').items():
        assert c.sha_tensor(t)==c.sha_tensor(expected[key])


def test_delta_chain_and_unchanged_tensor_hash(tmp_path):
    n='model.layers.0.mlp.down_proj.weight'
    tensors={n:torch.randn(32,32).bfloat16(), 'norm':torch.ones(32)}
    base=base_model(tmp_path,tensors)
    first={k:v.clone() for k,v in tensors.items()};first[n][0,0]+=1
    r1=export(tmp_path,'round0',first);c.pack_delta(r1,base)
    second={k:v.clone() for k,v in first.items()};second[n][1,1]+=2
    r2=export(tmp_path,'round1',second);c.pack_delta(r2,r1/'hf')
    for r in [r1,r2]:(r/'hf/model.safetensors').unlink()
    c.verify(r2,r2/'hf')
    assert torch.equal(load_file(r2/'hf/model.safetensors')[n],second[n])
    modified=load_file(base/'model.safetensors');modified['norm'][0]=2
    save_file(modified,base/'model.safetensors')
    with pytest.raises(ValueError,match='base tensor mismatch'):
        c.verify(r2)


def test_frozen_hybrid_assets(tmp_path):
    tensors={'model.language_model.norm.weight':torch.ones(16),
             'model.visual.norm.weight':torch.ones(8), 'mtp.fc.weight':torch.ones(4,4)}
    base=base_model(tmp_path,tensors)
    r=export(tmp_path,'export',{'model.language_model.norm.weight':tensors['model.language_model.norm.weight']})
    c.complete_frozen_assets(r,base)
    idx=json.loads((r/'hf/model.safetensors.index.json').read_text())
    assert set(idx['weight_map'])==set(tensors)


@pytest.mark.parametrize('updates', [{'lora_rank':0}, {'tensor_model_parallel_size':2},
                                     {'async_save':True}, {'release_train':True}, {'save':None},
                                     {'delta_rl_density':.0005}])
def test_adapter_only_rejects_unsafe_modes(updates):
    a=dict(save_adapter_only=True,lora_rank=1,delta_rl_density=0.,save='adapter')
    a.update(updates)
    with pytest.raises(ValueError):validate_adapter_only(SimpleNamespace(**a))


def test_parent_gpu_handoff_waits_for_eval():
    lane={'gpus':'0,1,2,3','run':'job','status':'running','phase':'train'}
    p={'lanes':[lane],'pending':[],'completed':[]}
    assert eligible_gpus(p)==set()
    lane.update(status='ready',phase='math4');assert eligible_gpus(p)==set()
    lane['status']='idle';assert eligible_gpus(p)==set()
    p['completed']=['job'];assert eligible_gpus(p)=={0,1,2,3}
    p['pending']=[{}];assert eligible_gpus(p)==set()


def test_grid_names():
    assert len(GRID)==12 and len(set(GRID))==12
    assert name('base','delta','1e-5')=='trace-base-raw-delta-d0.0005-lr1e-5'
    assert name('qwen3.5-9b-base','lora','3e-2')=='trace-qwen3.5-9b-base-raw-lora-r1-lr3e-2'


def test_prune_keeps_adapter_and_refuses_modified_export(tmp_path,monkeypatch):
    repo=tmp_path/'repo'
    (repo/'runs').mkdir(parents=True)
    monkeypatch.setattr(c,'__file__',str(repo/'scripts/local/tools/archive.py'))
    tensors={'weight':torch.ones(32,32,dtype=torch.bfloat16)}
    base=base_model(tmp_path,tensors)
    r=export(repo/'runs','trace-test-round0',tensors)
    native=r/'hf.megatron/iter_0000001';native.mkdir(parents=True)
    (native/'adapter_checkpoint.json').write_text('{}')
    save_file({'values':torch.ones(2)},native/'delta_rl.safetensors')
    original_adapter=(native/'delta_rl.safetensors').read_bytes()
    c.pack_delta(r,base)
    changed={'weight':tensors['weight']+1}
    save_file(changed,r/'hf/model.safetensors')
    with pytest.raises(ValueError,match='changed after packing'):c.prune(r)
    assert (r/'hf/model.safetensors').exists()
    save_file(tensors,r/'hf/model.safetensors')
    assert c.prune(r)['status']=='pruned'
    assert not (r/'hf/model.safetensors').exists()
    assert (native/'delta_rl.safetensors').read_bytes()==original_adapter
    c.verify(r,r/'hf')
    assert torch.equal(load_file(r/'hf/model.safetensors')['weight'],tensors['weight'])

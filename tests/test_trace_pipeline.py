import json
import subprocess
from pathlib import Path
import pytest
import torch
from safetensors.torch import load_file, save_file
from scripts.local.trace_pipeline.common import GRID, ORDER, ROOT, PY, choose, canonical, learning_rates


def test_model_method_scoped_rates_and_complete_selection():
    plan=dict(grid=GRID,order=ORDER,models={'4b':{},'9b':{'learning_rates':{
        'lora':['5e-5','1e-4','2e-4','5e-4'], 'delta':['5e-4','1e-3','2e-3']}}})
    for method in ['lora','delta']:
        assert learning_rates(plan,'4b',method)==ORDER
        rates=learning_rates(plan,'9b',method)
        assert set(rates)==set(plan['models']['9b']['learning_rates'][method])
        rows=[dict(lr=lr,average_score=i,average_content_nll=2) for i,lr in enumerate(rates)]
        assert choose(rows,rates)['lr']==rates[-1]
        with pytest.raises(AssertionError): choose(rows[:-1],rates)
        with pytest.raises(AssertionError): choose(rows+[dict(rows[0])],rates)
        with pytest.raises(AssertionError): choose(rows)


def test_selection_uses_validation_and_requires_all_seven_rates():
    rows=[dict(lr=lr,average_score=50,average_content_nll=2,OP=100-i) for i,lr in enumerate(GRID)]
    rows[3]['average_content_nll']=1
    assert choose(rows)['lr']=='2e-4'
    rows[5]['average_score']=51
    assert choose(rows)['lr']=='1e-3'
    with pytest.raises(AssertionError): choose(rows[:-1])
    with pytest.raises(AssertionError): choose(rows+[dict(rows[-1],lr='3e-3')])


def test_hybrid_base_verification_allows_only_audited_frozen_vector_casts():
    from scripts.local.tools.trace_compact_checkpoints import export_base
    base=torch.tensor([0.12345,1.23456],dtype=torch.float32)
    actual=base.bfloat16(); meta={}
    name='model.language_model.layers.0.linear_attn.A_log'
    expected=export_base(base,actual,name,meta)
    assert torch.equal(expected,actual)
    assert meta['export_dtype']=={name:'bfloat16'}
    changed=actual.clone(); changed[0]+=1
    assert not torch.equal(export_base(base,changed,name,{}),changed)
    with pytest.raises(ValueError):
        export_base(base,actual,'model.language_model.layers.0.mlp.down_proj.weight',{})


@pytest.mark.parametrize('method',['lora','delta'])
def test_hybrid_merge_consumes_canonical_adapters_and_sums_before_rounding(tmp_path,method):
    base=tmp_path/'base'; base.mkdir(); seq=tmp_path/'sequence'; seq.mkdir()
    name='model.language_model.layers.0.linear_attn.in_proj_b.weight'
    weight=torch.zeros(2,3,dtype=torch.bfloat16)
    save_file({name:weight,'model.visual.frozen.weight':torch.ones(2,dtype=torch.bfloat16)},base/'model.safetensors')
    (base/'model.safetensors.index.json').write_text(json.dumps({'weight_map':{name:'model.safetensors','model.visual.frozen.weight':'model.safetensors'}}))
    (seq/'plan.json').write_text(json.dumps(dict(model=str(base),method=method,lora_rank=1,lora_alpha=2)))
    expected=weight.float()
    for k in range(2):
        folder=tmp_path/f'sequence-round{k}'; folder.mkdir(); (folder/'training_complete.json').write_text('{}')
        if method=='lora':
            path=folder/'hf.megatron/iter_0000000/adapter'; path.mkdir(parents=True)
            a=torch.tensor([[.12,.23,.34]],dtype=torch.bfloat16)
            b=torch.tensor([[.045*(k+1)],[.067*(k+1)]],dtype=torch.bfloat16)
            prefix='base_model.model.'+canonical(name).removesuffix('.weight')
            save_file({prefix+'.lora_A.weight':a,prefix+'.lora_B.weight':b},path/'adapter_model.safetensors')
            (path/'adapter_config.json').write_text(json.dumps(dict(r=1,lora_alpha=2)))
            expected+=2*(b.float()@a.float())
        else:
            ids=torch.tensor([1,4]); values=torch.tensor([.123*(k+1),.456*(k+1)])
            torch.save({canonical(name):dict(indices=ids,values=values,base_values=weight.flatten()[ids],shape=(2,3))},folder/'canonical_delta.pt')
            expected.flatten().index_add_(0,ids,values)
    output=tmp_path/'merged'
    subprocess.run([str(PY),'-m','scripts.local.trace_pipeline.build_merge',str(seq),str(output),'1.0','0','1'],cwd=ROOT,check=True)
    actual=load_file(output/'model.safetensors')
    assert torch.equal(actual[name],expected.bfloat16())
    assert torch.equal(actual['model.visual.frozen.weight'],torch.ones(2,dtype=torch.bfloat16))


def test_chat_prompt_preserves_9b_and_removes_4b_empty_think(tmp_path,monkeypatch):
    monkeypatch.setenv('TRACE_GENERAL_OUT',str(tmp_path))
    from scripts.local.trace_pipeline.general_common import chat_prompt
    import scripts.local.trace_pipeline.general_common as common
    monkeypatch.setattr(common,'OUT',tmp_path)
    class Tokenizer:
        def apply_chat_template(self,*a,**kw):
            assert kw['enable_thinking'] is False
            return 'prefix<|im_start|>assistant\n<think>\n\n</think>\n\n'
    for remove in [True,False]:
        (tmp_path/'plan.json').write_text(json.dumps(dict(remove_empty_think=remove)))
        text=chat_prompt(Tokenizer(),'hello')
        assert text.endswith('<|im_start|>assistant\n') if remove else text.endswith('<think>\n\n</think>\n\n')

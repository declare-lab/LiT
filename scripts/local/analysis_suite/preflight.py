"""Check actual tensor counts, allocations, complete data coverage, dependencies."""
import ast,collections,hashlib,math
from pathlib import Path
from safetensors import safe_open
from transformers import AutoConfig,AutoTokenizer
from slime.utils import projection_layout as layout
from scripts.local.trace_pipeline.common import ROOT,read,write,rows
from scripts.local.analysis_suite.prepare import OUT

def main():
    p=read(OUT/'plan.json');model=Path(p['simpleqa'][0]['model'])
    cfg=AutoConfig.from_pretrained(model,local_files_only=True);shapes=layout.projection_shapes(cfg)
    sizes={k:o*i for k,(o,i) in shapes.items()};assert sum(sizes.values())==p['target_projection_parameters']
    actual=0
    for f in model.glob('*.safetensors'):
        with safe_open(f,framework='pt') as s:
            for k in s.keys():actual+=math.prod(s.get_slice(k).get_shape())
    assert actual==p['full_parameters']
    tree=ast.parse((ROOT/'slime/backends/megatron_utils/delta_rl.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='allocate_counts')
    ns={};exec(compile(ast.Module(body=[fn],type_ignores=[]),'<actual trainer allocation>','exec'),ns)
    results=[]
    for j in p['simpleqa']+p['trace_budgets']:
        if j['method']=='delta':
            counts=ns['allocate_counts'](sizes,j['density']);assert sum(counts.values())==j['trainable_parameters']
            assert all(0<counts[k]<=sizes[k] for k in sizes)
            results.append(dict(name=j['name'],parameters=sum(counts.values()),min_projection_count=min(counts.values())))
    d=Path(p['simpleqa_data']);train=rows(d/'round0/train.jsonl');test=rows(d/'round0/test.jsonl')
    assert len(test)==4326 and {r['id'] for r in test}==set(range(4326))
    counts=collections.Counter(r['id'] for r in train)
    assert len(train)==21632 and min(counts.values())==5 and max(counts.values())==6
    assert sum(n-5 for n in counts.values())==2
    assert {str(r) for r in train}=={str(r) for r in test}
    assert len({(j['lr'],j['method']) for j in p['simpleqa']})==3
    tokenizer=AutoTokenizer.from_pretrained(model,local_files_only=True)
    eos=tokenizer.convert_tokens_to_ids('<|endoftext|>');assert isinstance(eos,int)
    files=list((ROOT/'scripts/local/analysis_suite').glob('*.py'))+list((ROOT/'scripts/local/analysis_suite').glob('*.sh'))
    hashes={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in files}
    write(OUT/'cpu_preflight.json',dict(passed=True,model_parameters=actual,allocations=results,questions=4326,epochs=5,padding=2,steps=169,code_sha256=hashes,data_sha256={str(f):hashlib.sha256(f.read_bytes()).hexdigest() for f in (d/'round0').glob('*.jsonl')}))
    print('CPU preflight passed:',results)
if __name__=='__main__':main()

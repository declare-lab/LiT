"""Original W0 + scaled sum of independent raw updates; a single BF16 rounding."""
import argparse,hashlib,json,shutil
from scripts.local.trace_pipeline.common import canonical
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import load_file,save_file

def main():
    ap=argparse.ArgumentParser();ap.add_argument('sequence');ap.add_argument('output');ap.add_argument('scale',type=float);ap.add_argument('tasks',nargs='+',type=int);a=ap.parse_args()
    torch.set_num_threads(4)
    seq=Path(a.sequence);plan=json.loads((seq/'plan.json').read_text());base=Path(plan['model']);out=Path(a.output)
    assert not out.exists();out.mkdir(parents=True)
    states=[];sources=[]
    for k in a.tasks:
        folder=seq.parent/f'{seq.name}-round{k}'
        assert (folder/'training_complete.json').exists()
        if plan['method']=='lora':
            paths=list(folder.glob('hf.megatron/iter_*/adapter/adapter_model.safetensors'));assert len(paths)==1
            config=json.loads(paths[0].with_name('adapter_config.json').read_text())
            assert config['r']==1 and config['lora_alpha']==plan['lora_alpha']==2 and not config.get('use_rslora')
            states.append(load_file(paths[0]));sources.append(str(paths[0]))
        else:
            path=folder/'canonical_delta.pt';states.append(torch.load(path,map_location='cpu',weights_only=True));sources.append(str(path))
    index=json.loads((base/'model.safetensors.index.json').read_text());changed=0;hashes={};consumed=[set() for _ in states]
    for shard in sorted(set(index['weight_map'].values())):
        tensors={}
        with safe_open(base/shard,framework='pt') as reader:
            for name in reader.keys():
                original=reader.get_tensor(name);delta=None
                for i,state in enumerate(states):
                    if plan['method']=='lora':
                        prefix='base_model.model.'+canonical(name).removesuffix('.weight')
                        ak,bk=prefix+'.lora_A.weight',prefix+'.lora_B.weight'
                        if ak not in state:continue
                        update=(state[bk].float()@state[ak].float())*(plan['lora_alpha']/plan['lora_rank'])
                        if delta is None:delta=torch.zeros_like(original,dtype=torch.float32)
                        delta.add_(update);consumed[i].update([ak,bk])
                    elif canonical(name) in state:
                        s=state[canonical(name)];assert tuple(original.shape)==tuple(s['shape'])
                        assert torch.equal(original.flatten()[s['indices']],s['base_values'])
                        if delta is None:delta=torch.zeros_like(original,dtype=torch.float32)
                        delta.view(-1).index_add_(0,s['indices'],s['values']);consumed[i].add(canonical(name))
                merged=original if delta is None else (original.float()+a.scale*delta).to(original.dtype)
                changed+=int(torch.count_nonzero(merged!=original))
                hashes[name]=hashlib.sha256(merged.contiguous().view(torch.uint8).numpy().tobytes()).hexdigest()
                tensors[name]=merged.contiguous()
        save_file(tensors,out/shard,metadata={'format':'pt'})
    for state,used in zip(states,consumed,strict=True):assert set(state)==used,(set(state)-used)
    for p in base.iterdir():
        if p.is_file() and p.suffix not in ['.safetensors','.bin','.pt']:shutil.copy2(p,out/p.name)
    (out/'merge_audit.json').write_text(json.dumps(dict(base=str(base),tasks=a.tasks,scale=a.scale,sources=sources,
        changed_coordinates=changed,merge='FP32 CPU sum of raw updates then BF16 once',tensor_sha256=hashes),indent=2)+'\n')

if __name__=='__main__':main()

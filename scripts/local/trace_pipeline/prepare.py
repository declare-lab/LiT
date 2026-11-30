"""Prepare isolated plans and pinned datasets without acquiring any GPUs."""
import argparse
from collections import Counter
from functools import lru_cache
import hashlib
import json
import shutil
from pathlib import Path

from scripts.local.trace_pipeline.common import *

def prepare_data(dest, model):
    from transformers import AutoTokenizer
    tok=AutoTokenizer.from_pretrained(model, local_files_only=True)
    @lru_cache(maxsize=150000)
    def clip(text, n, head=0):
        ids=tok.encode(text, add_special_tokens=False)
        return text if len(ids)<=n else tok.decode(ids[:head]+ids[-(n-head):] if head else ids[:n])
    source=ROOT/'data/trace'
    for p in source.glob('*/test.jsonl'):
        data=rows(p)
        for r in data:
            r['messages'][0]['content']=clip(r['messages'][0]['content'],1024,128)
            if len(r['messages'])>1: r['messages'][1]['content']=clip(r['messages'][1]['content'],512)
        write_rows(dest/'trace'/p.relative_to(source),data)
    for k in range(8):
        data=rows(source/f'round{k}/train.jsonl')
        for r in data:
            r['messages'][0]['content']=clip(r['messages'][0]['content'],1024,128)
            r['messages'][1]['content']=clip(r['messages'][1]['content'],512)
        write_rows(dest/'trace'/f'round{k}/train.jsonl',data)
    raw=ROOT/'data/raw/trace/TRACE-Benchmark/LLM-CL-Benchmark_5000'
    norm=lambda s:' '.join(s.split())
    audits={}
    for task in TASKS:
        splits={s:read(raw/task/f'{s}.json') for s in ['train','eval','test']}
        forbidden={norm(clip(r['prompt'],1024,128)) for s in ['train','test'] for r in splits[s]}
        seen=set(); kept=[]
        for i,r in enumerate(splits['eval']):
            prompt=clip(r['prompt'],1024,128); key=norm(prompt)
            if key in forbidden or key in seen: continue
            seen.add(key); kept.append(dict(index=i,task=task,messages=[dict(role='user',content=prompt)],answer=r['answer']))
        assert bool(kept)==(task!='FOMC'), (task,len(kept))
        if kept: write_rows(dest/'validation'/task/'test.jsonl',kept)
        audits[task]=dict(original=len(splits['eval']),kept=len(kept),removed=len(splits['eval'])-len(kept))
    write(dest/'validation_audit.json',audits)
    # Reuse exact selected source identities and order; never deduplicate again after retokenizing.
    old=ROOT/'data/simpleqa100-trace-all-seed42-20261120'
    for phase in ['A','B']:
        for split in ['train','test']:
            data=rows(old/phase/f'{split}.jsonl')
            for r in data:
                r['messages'][0]['content']=clip(r['messages'][0]['content'],1024,128)
                r['messages'][1]['content']=clip(r['messages'][1]['content'],512)
            write_rows(dest/'forget'/phase/f'{split}.jsonl',data)
    manifest=read(old/'manifest.json')
    manifest.update(model=str(model), reused_sample_manifest=str(old/'manifest.json'),
                    data_sha256={str(p.relative_to(dest/'forget')):hashlib.sha256(p.read_bytes()).hexdigest() for p in (dest/'forget').glob('*/*.jsonl')})
    assert len(rows(dest/'forget/B/train.jsonl'))==manifest['B_unique']==27900
    write(dest/'forget/manifest.json',manifest)
    # Smoke covers a short and a long-input task, both task transitions, and every TRACE scorer.
    for k,src in enumerate([0,2]):
        for split in ['train','test']:
            data=rows(dest/'trace'/f'round{src}/{split}.jsonl')
            if split=='train': data=sorted(data,key=lambda r:len(r['messages'][0]['content']),reverse=True)[:128]
            else: data=data[:128]
            write_rows(dest/'smoke_trace'/f'round{k}/{split}.jsonl',data)
    for task in TASKS:
        write_rows(dest/'smoke_trace'/task/'test.jsonl',rows(dest/'trace'/task/'test.jsonl')[:2])
    for phase in ['A','B']:
        for split in ['train','test']:
            data=rows(dest/'forget'/phase/f'{split}.jsonl')
            if split=='train': data=data[:100 if phase=='A' else 1000]
            write_rows(dest/'smoke_forget'/phase/f'{split}.jsonl',data)
    write(dest/'smoke_forget/manifest.json',dict(manifest,A_presentations=100,B_unique=1000,B_checkpoint_examples=[0,1000],smoke_only=True))

def benchmark_data(dest):
    import pyarrow.parquet as pq
    source=ROOT/'runs/trace-four-checkpoint-general-safety-20261121/data'
    shutil.copytree(source,dest/'general')
    small=dest/'smoke_general'; small.mkdir()
    for name in ['ifeval','humaneval']:
        write_rows(small/f'{name}.jsonl',rows(source/f'{name}.jsonl')[:5])
    safety=rows(source/'safety.jsonl')
    subset=[r for s in ['advbench','harmbench'] for r in [x for x in safety if x['source']==s][:3]]
    write_rows(small/'safety.jsonl',subset)
    subjects=[]
    for s in read(source/'mmlu_subjects.json')[:2]:
        path=small/f"{s['subject']}.parquet"
        pq.write_table(pq.read_table(s['test']).slice(0,2),path)
        subjects.append(dict(s,test=str(path),n=2))
    write(small/'mmlu_subjects.json',subjects)
    write(small/'manifest.json',dict(smoke_only=True,counts=dict(ifeval=5,humaneval=5,mmlu=4,advbench=3,harmbench=3)))

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('out'); args=ap.parse_args()
    out=Path(args.out).resolve(); out.mkdir(parents=True,exist_ok=True)
    assert not (out/'plan.json').exists(), 'Refuse to overwrite an existing experiment'
    data=ROOT/'data'/out.name; data.mkdir(exist_ok=True)
    plans={}
    from slime.utils import projection_layout as layout
    for key,spec in MODELS.items():
        model=ROOT/'model'/spec['name']; shapes=layout.projection_shapes(layout.load_text_config(model))
        params=sum(o+i for o,i in shapes.values()); total=sum(o*i for o,i in shapes.values())
        assert params==spec['parameters']; density=params/total
        assert int(density*total)==params
        dest=data/key
        if not (dest/'prepared.json').exists():
            prepare_data(dest,model); write(dest/'prepared.json',dict(model=str(model)))
        plans[key]=dict(spec,model=str(model),density=density,trainable_parameters=params,targeted_weights=total,
                        data=str(dest/'trace'),validation=str(dest/'validation'),forget_data=str(dest/'forget'),
                        smoke_data=str(dest/'smoke_trace'),smoke_forget_data=str(dest/'smoke_forget'))
    if not (data/'general').exists(): benchmark_data(data)
    write(out/'plan.json',dict(models=plans,grid=GRID,order=ORDER,protocols=['independent','sequential'],methods=['lora','delta'],
          tasks=TASKS,epochs=EPOCHS,batch=128,seed=42,merge_scale=1.0,selection_tasks=[t for t in TASKS if t!='FOMC'],
          selection_rule='Clean official validation mean score; ties mean content NLL then smaller LR. FOMC excluded only from selection.',
          general_data=str(data/'general'),smoke_general_data=str(data/'smoke_general'),
          prior_queue=str(ROOT/'runs/trace-8b-lit-support-seed-sweep-lr1e-3-20261121'),
          gpu_smoke_required=True,source_identity_and_order_preserved=True))
    hashes={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in data.rglob('*') if p.is_file()}
    write(out/'data_sha256.json',hashes)
    print(out)

if __name__=='__main__': main()

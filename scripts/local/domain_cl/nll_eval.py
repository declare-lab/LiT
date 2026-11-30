"""Post-training teacher-forced NLL at every domain task boundary; content/EOS separate."""
import csv
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3]

def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n');tmp.replace(p)


def batch_losses(model,encoded,pad_id,projection_chunk=128):
    import torch
    import torch.nn.functional as F
    device=next(model.parameters()).device
    width=max(len(x['prompt_ids'])+len(x['answer_ids'])+1 for x in encoded)
    ids=torch.full((len(encoded),width),pad_id,dtype=torch.long,device=device)
    mask=torch.zeros_like(ids)
    positions=[];labels=[];spans=[]
    for b,r in enumerate(encoded):
        prompt,answer=r['prompt_ids'],r['answer_ids']
        assert prompt and answer
        response=answer+[r['eos_id']];seq=prompt+response
        ids[b,:len(seq)]=torch.tensor(seq,device=device);mask[b,:len(seq)]=1
        start=len(labels);labels.extend(response);spans.append((start,len(labels)))
        positions.extend((b,len(prompt)+i-1) for i in range(len(response)))
    with torch.inference_mode():
        hidden=model.model(input_ids=ids,attention_mask=mask,use_cache=False).last_hidden_state
        pos=torch.tensor(positions,device=device)
        chosen=hidden[pos[:,0],pos[:,1]]
        target=torch.tensor(labels,device=device)
        chunks=[];choices={}
        for start in range(0,len(labels),projection_chunk):
            logits=model.lm_head(chosen[start:start+projection_chunk]).float()
            chunks.append(F.cross_entropy(logits,target[start:start+projection_chunk],reduction='none').double().cpu())
            for b,(first,end) in enumerate(spans):
                legal=encoded[b].get('choice_ids')
                if legal and start<=first<start+len(logits):
                    v=logits[first-start,legal];gold=labels[first]
                    assert gold in legal
                    choices[b]=float((torch.logsumexp(v,dim=0)-v[legal.index(gold)]).item())
            del logits
        losses=torch.cat(chunks)
    result=[]
    for b,(start,end) in enumerate(spans):
        values=losses[start:end];n=end-start-1;content=float(values[:-1].sum());eos=float(values[-1])
        assert math.isfinite(content) and math.isfinite(eos)
        result.append(dict(content_loss_sum=content,content_tokens=n,content_nll=content/n,eos_nll=eos,
            with_eos_nll=(content+eos)/(n+1),choice_nll=choices.get(b)))
    return result


def worker(sequence,shard):
    import torch
    from transformers import AutoModelForCausalLM,AutoTokenizer
    torch.set_num_threads(2);torch.manual_seed(42)
    seq=Path(sequence);plan=json.loads((seq/'plan.json').read_text());out=seq/'nll_eval'
    tok=AutoTokenizer.from_pretrained(plan['model']);eos=tok.convert_tokens_to_ids('<|endoftext|>')
    datasets={};sources={}
    for task in plan['tasks']:
        path=Path(plan['data'])/task/'test.jsonl';sources[task]=hashlib.sha256(path.read_bytes()).hexdigest()
        rows=[json.loads(l) for l in path.read_text().splitlines()][shard::4]
        assert len(rows)==125
        encoded=[]
        for r in rows:
            prompt=tok(r['messages'][0]['content'],add_special_tokens=False)['input_ids']
            answer=tok(r['answer'],add_special_tokens=False)['input_ids']
            legal=None
            if task in ['CaseHOLD','MedQA']:
                choices='ABCDE' if task=='CaseHOLD' else 'ABCD'
                choices_ids=[tok(c,add_special_tokens=False)['input_ids'] for c in choices]
                assert all(len(x)==1 for x in choices_ids) and len(answer)==1
                legal=[x[0] for x in choices_ids]
            encoded.append(dict(index=r['index'],source_id=r['source_id'],prompt_ids=prompt,answer_ids=answer,eos_id=eos,choice_ids=legal))
        datasets[task]=encoded
    for k in range(-1,4):
        tasks=plan['tasks'] if k<0 else plan['tasks'][:k+1]
        dest=out/f'round{k}';dest.mkdir(parents=True,exist_ok=True)
        if all((dest/f'{t}.shard{shard}.jsonl').exists() for t in tasks):continue
        modelpath=plan['model'] if k<0 else str(seq.parent/f'{seq.name}-round{k}'/'hf')
        assert Path(modelpath,'model.safetensors.index.json').exists()
        started=time.monotonic()
        model=AutoModelForCausalLM.from_pretrained(modelpath,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'})
        assert model.config.model_type=='qwen3','This post-hoc evaluator currently supports the requested Qwen3-8B run'
        model.eval()
        for task in tasks:
            target=dest/f'{task}.shard{shard}.jsonl'
            if target.exists():continue
            rows=sorted(datasets[task],key=lambda r:len(r['prompt_ids'])+len(r['answer_ids']))
            results=[]
            for offset in range(0,len(rows),8):
                batch=rows[offset:offset+8];metrics=batch_losses(model,batch,eos)
                for row,metric in zip(batch,metrics,strict=True):
                    results.append(dict(index=row['index'],source_id=row['source_id'],**metric))
            results.sort(key=lambda r:r['index'])
            tmp=target.with_suffix('.tmp')
            with tmp.open('w') as f:
                for r in results:f.write(json.dumps(r,ensure_ascii=False)+'\n')
            tmp.replace(target)
            print('stage',k,'task',task,'shard',shard,'n',len(results),flush=True)
        del model;gc.collect();torch.cuda.empty_cache()
        write(dest/f'shard{shard}.complete.json',dict(stage=k,shard=shard,tasks=tasks,seconds=time.monotonic()-started,source_hashes=sources))


def summarize(sequence):
    seq=Path(sequence);plan=json.loads((seq/'plan.json').read_text());out=seq/'nll_eval';matrix={};rows=[]
    for k in range(-1,4):
        matrix[str(k)]={}
        for task in plan['tasks'] if k<0 else plan['tasks'][:k+1]:
            samples=[]
            for shard in range(4):samples.extend(json.loads(l) for l in (out/f'round{k}'/f'{task}.shard{shard}.jsonl').read_text().splitlines())
            samples.sort(key=lambda r:r['index']);assert len(samples)==500 and [r['index'] for r in samples]==list(range(500))
            original=[json.loads(l) for l in (Path(plan['data'])/task/'test.jsonl').read_text().splitlines()]
            assert [r['source_id'] for r in samples]==[r['source_id'] for r in original]
            content=sum(r['content_loss_sum'] for r in samples);tokens=sum(r['content_tokens'] for r in samples);eos=sum(r['eos_nll'] for r in samples)
            result=dict(n=500,content_nll=content/tokens,content_tokens=tokens,eos_nll=eos/500,
                with_eos_nll=(content+eos)/(tokens+500),mean_example_content_nll=sum(r['content_nll'] for r in samples)/500,
                choice_nll=sum(r['choice_nll'] for r in samples)/500 if task in ['CaseHOLD','MedQA'] else None)
            stage=plan['tasks'].index(task)
            if k>=stage:
                initial=result['content_nll'] if k==stage else matrix[str(stage)][task]['content_nll']
                result.update(immediate_content_nll=initial,forgetting_delta_nll=result['content_nll']-initial)
            if k==stage:
                log=seq.parent/f'{seq.name}-round{k}'/'test_nll.jsonl'
                records=[json.loads(l) for l in log.read_text().splitlines()];old=records[-1]['test_nll']
                result.update(megatron_with_eos_nll=old,hf_minus_megatron_nll=result['with_eos_nll']-old)
            matrix[str(k)][task]=result
            rows.append(dict(model=Path(plan['model']).name,method=plan['method'],stage=k,task=task,**result))
    write(out/'matrix.json',matrix)
    fields=list(dict.fromkeys(key for r in rows for key in r))
    with (out/'results.csv').open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    write(out/'complete.json',dict(stages=5,cells=len(rows),examples_per_cell=500,primary='full-vocabulary reference-content token NLL; exclude prompt and EOS',precision='bf16 weights; float32 log probabilities; float64 sums',teacher_forcing=True))


def evaluate_sequence(sequence):
    seq=Path(sequence);plan=json.loads((seq/'plan.json').read_text());out=seq/'nll_eval';out.mkdir(exist_ok=True)
    if (out/'complete.json').exists():return
    processes=[];started=time.monotonic()
    write(out/'status.json',dict(phase='running',gpus=plan['gpus']))
    try:
        for shard,gpu in enumerate(plan['gpus']):
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',TOKENIZERS_PARALLELISM='false',PYTHONPATH=str(ROOT))
            with (out/f'worker{shard}.log').open('a') as log:
                p=subprocess.Popen([sys.executable,'-m','scripts.local.domain_cl.nll_eval','worker',str(seq),str(shard)],cwd=ROOT,env=env,stdout=log,stderr=subprocess.STDOUT)
            processes.append(p)
        while any(p.poll() is None for p in processes):
            if any(p.poll() not in [None,0] for p in processes):raise RuntimeError('NLL worker failed; exports retained; inspect worker logs')
            time.sleep(3)
        assert all(p.returncode==0 for p in processes)
        summarize(seq)
        write(out/'status.json',dict(phase='completed',seconds=time.monotonic()-started))
    except BaseException:
        for p in processes:
            if p.poll() is None:p.terminate()
        for p in processes:
            try:p.wait(timeout=15)
            except subprocess.TimeoutExpired:p.kill();p.wait()
        write(out/'status.json',dict(phase='failed',exports_preserved=True));raise

if __name__=='__main__':
    if sys.argv[1]=='worker':worker(sys.argv[2],int(sys.argv[3]))
    else:evaluate_sequence(sys.argv[1])

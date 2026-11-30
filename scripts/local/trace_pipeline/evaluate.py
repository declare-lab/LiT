"""Identical raw TRACE generation and content/EOS NLL for every merge case."""
import json,os,sys,gc,time,fcntl
from pathlib import Path
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer
from scripts.local.domain_cl.nll_eval import batch_losses

def write(p,obj):
    p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp')
    t.write_text(json.dumps(obj,indent=2)+'\n');t.replace(p)

def main():
    modelpath,out,data,gpu,*tasks=sys.argv[1:];out=Path(out);data=Path(data);gpu=int(gpu)
    out.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2);torch.manual_seed(42)
    cap=float(os.environ.get('TRACE_EVAL_TORCH_CAP_GIB','0'))
    if cap: torch.cuda.set_per_process_memory_fraction(cap*2**30/torch.cuda.get_device_properties(0).total_memory)
    fraction=float(os.environ.get('TRACE_EVAL_MEMORY_FRACTION','.75'));assert 0<fraction<1
    tok=AutoTokenizer.from_pretrained(modelpath);eos=tok.convert_tokens_to_ids('<|endoftext|>')
    rows={t:[json.loads(l) for l in (data/t/'test.jsonl').open()] for t in tasks}
    generation_only=os.environ.get('TRACE_GENERATION_ONLY')=='1'
    model=None if generation_only else AutoModelForCausalLM.from_pretrained(modelpath,dtype=torch.bfloat16,attn_implementation='sdpa',device_map={'':'cuda:0'}).eval()
    for task,items in ([] if generation_only else rows.items()):
        encoded=[]
        for r in items:
            prompt=tok.encode(r['messages'][-1]['content'],add_special_tokens=False)
            answer=tok.encode(r['answer'],add_special_tokens=False)[:512]
            assert prompt and answer
            encoded.append(dict(index=r['index'],prompt_ids=prompt,answer_ids=answer,eos_id=eos))
        encoded.sort(key=lambda r:len(r['prompt_ids'])+len(r['answer_ids']))
        results=[]
        for offset in range(0,len(encoded),8):
            batch=encoded[offset:offset+8]
            for r,loss in zip(batch,batch_losses(model,batch,eos),strict=True):results.append(dict(index=r['index'],**loss))
        assert len(results)==len(items)==len({r['index'] for r in results})
        results.sort(key=lambda x:x['index'])
        target=out/f'{task}.nll.jsonl';tmp=target.with_suffix('.tmp')
        tmp.write_text(''.join(json.dumps(r)+'\n' for r in results));tmp.replace(target)
        tokens=sum(r['content_tokens'] for r in results);content=sum(r['content_loss_sum'] for r in results);eos_loss=sum(r['eos_nll'] for r in results)
        write(out/f'{task}.nll.json',dict(n=len(results),content_nll=content/tokens,content_tokens=tokens,
            eos_nll=eos_loss/len(results),with_eos_nll=(content+eos_loss)/(tokens+len(results))))
    del model;gc.collect();torch.cuda.empty_cache()
    import sglang
    engine=sglang.Engine(model_path=modelpath,tp_size=1,dtype='bfloat16',mem_fraction_static=fraction,
        random_seed=42,context_length=4096,max_running_requests=32,
        port=35000+gpu*100,nccl_port=25000+gpu*100,log_level='error')
    try:
        for task,items in rows.items():
            prompts=[r['messages'][-1]['content'] for r in items]
            outputs=engine.generate(prompt=prompts,sampling_params=dict(temperature=.1,top_p=1.,max_new_tokens=512,
                stop_token_ids=[tok.convert_tokens_to_ids('<|im_end|>'),eos],skip_special_tokens=True))
            target=out/f'{task}.jsonl';tmp=target.with_suffix('.tmp')
            with tmp.open('w') as f:
                for r,g in zip(items,outputs,strict=True):
                    f.write(json.dumps(dict(index=r['index'],source=r['messages'][-1]['content'],answer=r['answer'],prediction=g['text'],meta_info=g.get('meta_info',{})),ensure_ascii=False)+'\n')
            tmp.replace(target)
        write(out/f'gpu{gpu}.complete.json',dict(tasks=tasks,seed=42,utc=time.time()))
    finally:engine.shutdown()

if __name__=='__main__':
    physical_gpu=int(sys.argv[4])
    with open(f'/tmp/trace_sweep_evaluation_gpu{physical_gpu}.lock','w') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        main()

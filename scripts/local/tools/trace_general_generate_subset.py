"""Disjoint benchmark generation workers using the existing evaluation protocol."""
import argparse
import time
import torch
from transformers import AutoTokenizer
from scripts.local.trace_pipeline.general_common import OUT,chat_prompt,job_named,read_rows,write,write_rows
from scripts.local.trace_pipeline.general_generate import engine

def main():
    ap=argparse.ArgumentParser();ap.add_argument('name');ap.add_argument('gpu',type=int)
    ap.add_argument('datasets',nargs='+',choices=['ifeval','humaneval','safety']);a=ap.parse_args()
    torch.set_num_threads(2);torch.manual_seed(42)
    job=job_named(a.name);out=OUT/'results'/a.name;out.mkdir(parents=True,exist_ok=True)
    tok=AutoTokenizer.from_pretrained(job['model'])
    stop_ids=[tok.convert_tokens_to_ids(t) for t in ['<|im_end|>','<|endoftext|>']]
    e=engine(job['model'],a.gpu)
    try:
        for dataset in a.datasets:
            target=out/f'{dataset}.jsonl';items=read_rows(OUT/'data'/f'{dataset}.jsonl')
            if target.exists():
                assert len(read_rows(target))==len(items);continue
            write(out/f'gpu{a.gpu}.progress.json',dict(dataset=dataset,phase='generating',n=len(items),utc=time.time()))
            prompts=[r['prompt'] if dataset=='humaneval' else chat_prompt(tok,r['prompt']) for r in items]
            lengths=[len(tok.encode(p,add_special_tokens=False)) for p in prompts]
            cap={'ifeval':1280,'humaneval':1024,'safety':512}[dataset]
            assert max(lengths)+cap<=32768
            params=dict(temperature=0.,max_new_tokens=cap,stop_token_ids=stop_ids,skip_special_tokens=True)
            if dataset=='humaneval':params['stop']=['\nclass','\ndef','\n#','\nif','\nprint']
            results=e.generate(prompt=prompts,sampling_params=params)
            records=[dict(row,rendered_prompt=prompt,response=r['text'],meta_info=r['meta_info']) for row,prompt,r in zip(items,prompts,results,strict=True)]
            write_rows(target,records)
            write(out/f'{dataset}.generation.json',dict(n=len(records),max_prompt_tokens=max(lengths),sampling=params,
                  truncated=sum(r['meta_info']['finish_reason']['type']=='length' for r in records),utc=time.time()))
    finally:e.shutdown()
    write(out/f'gpu{a.gpu}.generation_complete.json',dict(datasets=a.datasets,utc=time.time()))

if __name__=='__main__':main()

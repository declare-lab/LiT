"""One shard on one GPU; identical raw prompts to SFT, deterministic decoding."""
import json,os,sys
from pathlib import Path

def main():
    seq=Path(sys.argv[1]);k,shard=map(int,sys.argv[2:4]);plan=json.loads((seq/'plan.json').read_text())
    model=plan['model'] if k<0 else str(seq.parent/f'{seq.name}-round{k}'/'hf')
    tasks=plan['tasks'] if k<0 else plan['tasks'][:k+1]
    out=seq/'eval'/f'round{k}';out.mkdir(parents=True,exist_ok=True)
    from transformers import AutoTokenizer
    import sglang
    tok=AutoTokenizer.from_pretrained(model)
    engine=sglang.Engine(model_path=model,tp_size=1,mem_fraction_static=.4,random_seed=42,
        port=int(os.environ['SGLANG_PORT']),nccl_port=int(os.environ['SGLANG_NCCL_PORT']),
        dtype='bfloat16',context_length=32768,log_level='error')
    try:
        for task in tasks:
            path=out/f'{task}.shard{shard}.jsonl'
            assert not path.exists(),path
            rows=[json.loads(l) for l in (Path(plan['data'])/task/'test.jsonl').read_text().splitlines()][shard::4]
            prompts=[r['messages'][0]['content'] for r in rows]
            params=dict(temperature=0,top_p=1,max_new_tokens=4096 if task=='MATH' else 512,
                stop_token_ids=[tok.convert_tokens_to_ids('<|endoftext|>')],skip_special_tokens=True)
            if task in ['CaseHOLD','MedQA']:
                params.update(regex='[ABCDE]' if task=='CaseHOLD' else '[ABCD]',max_new_tokens=8)
            result=engine.generate(prompt=prompts,sampling_params=params)
            with path.with_suffix('.tmp').open('w') as f:
                for row,g in zip(rows,result,strict=True):
                    f.write(json.dumps(dict(row,prediction=g['text'],generation_meta=g.get('meta_info',{})),ensure_ascii=False)+'\n')
            path.with_suffix('.tmp').replace(path)
            print(task,len(rows),'done',flush=True)
    finally:engine.shutdown()
if __name__=='__main__':main()

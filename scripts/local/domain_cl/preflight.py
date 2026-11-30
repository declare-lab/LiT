import json,math,hashlib
from pathlib import Path
from transformers import AutoTokenizer,AutoConfig
from slime.utils import projection_layout as layout
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'runs/domain-cl-20261118';DATA=ROOT/'data/domain-cl-5000-seed42-20261118'
def write(p,v):p.write_text(json.dumps(v,indent=2)+'\n')
def main():
    manifest=json.loads((DATA/'manifest.json').read_text())
    for p,h in manifest['files'].items():assert hashlib.sha256((DATA/p).read_bytes()).hexdigest()==h
    plan=dict(tasks=manifest['task_order'],data=str(DATA),epochs=[3]*4,batch=64,tail_batch=24,updates_per_task=235,lr='2e-4',
      seed=42,train_per_task=5000,test_per_task=500,precision='bf16',prompt='raw identical user text in train and eval',
      lora_rank=1,lora_alpha=32,fresh_adapter_each_task=True,fresh_optimizer_each_task=True,fixed_coordinates_seed=42,
      evaluation=dict(temperature=0,samples_per_question=1,choices='constrained label decoding',math_max_new_tokens=4096,
        metrics=['accuracy','drop_pp_from_immediate','relative_drop_pct_from_immediate','lost_fraction_of_initially_correct','gained_fraction_of_initially_incorrect']),jobs=[])
    lengths={}
    for mi,(name,cfg) in enumerate([('Qwen3-4B-Base','qwen3-4B'),('Qwen3-8B-Base','qwen3-8B'),('Qwen3.5-9B-Base','qwen3.5-9B')]):
        model=ROOT/'model'/name;config=AutoConfig.from_pretrained(model,trust_remote_code=True)
        shapes=layout.projection_shapes(layout.text_config(config),layout.TARGETS)
        count=sum(r+c for r,c in shapes.values());total=sum(r*c for r,c in shapes.values());density=count/total
        while int(density*total)<count:density=math.nextafter(density,math.inf)
        assert int(density*total)==count
        tok=AutoTokenizer.from_pretrained(model);lens={}
        for t in plan['tasks']:
            train=[json.loads(l) for l in (DATA/t/'train.jsonl').read_text().splitlines()]
            test=[json.loads(l) for l in (DATA/t/'test.jsonl').read_text().splitlines()]
            p=[len(x) for x in tok([r['messages'][0]['content'] for r in train],add_special_tokens=False)['input_ids']]
            a=[len(x)+1 for x in tok([r['answer'] for r in train],add_special_tokens=False)['input_ids']]
            ev=[len(x) for x in tok([r['messages'][0]['content'] for r in test],add_special_tokens=False)['input_ids']]
            lengths_all=[x+y for x,y in zip(p,a)]
            assert max(lengths_all)<32768 and max(ev)+(4096 if t=='MATH' else 512)<32768
            lens[t]=dict(max_train=max(lengths_all),mean_train=sum(lengths_all)/len(lengths_all),max_eval_prompt=max(ev),truncated=0)
        lengths[name]=lens
        for method in ['lora','delta']:
            run=f'trace-domain-{name.lower()}-{method}-r1match-lr2e-4-seed42-20261118'
            seq=ROOT/'runs'/run;seq.mkdir(exist_ok=True)
            job={**{k:v for k,v in plan.items() if k!='jobs'},'method':method,'model':str(model),'model_cfg':cfg,
                 'trainable_parameters':count,'targeted_weights':total,'density':density,'sequence':str(seq),'name':run,
                 'gpus':list(range(4)) if method=='lora' else list(range(4,8)), 'lane':70+2*mi+(method=='delta')}
            write(seq/'plan.json',job);plan['jobs'].append(job)
        print(name,count,total,density,lens,flush=True)
    plan['data_manifest_sha256']=hashlib.sha256((DATA/'manifest.json').read_bytes()).hexdigest()
    write(OUT/'plan.json',plan);write(OUT/'preflight.json',dict(lengths=lengths,complete=True))
if __name__=='__main__':main()

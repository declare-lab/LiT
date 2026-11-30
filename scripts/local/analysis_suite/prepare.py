"""Prepare user-authorized full SimpleQA geometry and subsequent TRACE budget queue."""
import os
import csv, hashlib, json, math, random
from pathlib import Path
from scripts.local.trace_pipeline.common import ROOT, TASKS, EPOCHS, write, write_rows
OUT=ROOT/'runs/simpleqa-full-geometry-and-trace-budgets-20261124'
FULL=8190735360
TARGET=6945767424
K0=2727936

def main():
    assert not (OUT/'plan.json').exists(), 'Refuse overwrite'
    hub=Path(os.environ.get('HF_HOME', str(Path.home()/'.cache/huggingface')))/'hub'
    source,=(hub/'datasets--basicv8vc--SimpleQA/snapshots').glob('*/simple_qa_test_set.csv')
    original=list(csv.DictReader(source.open()))
    assert len(original)==4326 and all(r['problem'] and r['answer'] for r in original)
    rows=[dict(id=i, task='SimpleQA', messages=[dict(role='user',content=r['problem']),dict(role='assistant',content=r['answer'])]) for i,r in enumerate(original)]
    data=ROOT/'data/simpleqa-full4326-seed42-20261124'
    assert not data.exists()
    training=[];rng=random.Random(42)
    for _ in range(5):training.extend(rng.sample(rows,len(rows)))
    extra=(-len(training))%128
    training.extend(rng.sample(rows,extra))
    write_rows(data/'round0/train.jsonl',training)
    write_rows(data/'round0/test.jsonl',rows)
    write(data/'manifest.json',dict(source=str(source),sha256=hashlib.sha256(source.read_bytes()).hexdigest(),questions=len(rows),epochs=5,padded_examples=extra,total_presentations=len(training),held_out=False,training_order_seed=42))
    # Tiny evaluation data is solely an implementation check, never a scientific score.
    smoke=OUT/'smoke_trace_data'
    for k,task in enumerate(TASKS):
        src=ROOT/'data/trace'/f'round{k}'
        for split in ['train','test']:
            records=[json.loads(x) for x in (src/f'{split}.jsonl').read_text().splitlines()]
            write_rows(smoke/f'round{k}'/f'{split}.jsonl',records[:128 if split=='train' else 2])
    common=dict(model=str(ROOT/'model/Qwen3-8B-Base'),model_cfg='qwen3-8B',seed=42,batch=128,optimizer='adam',precision='bf16',lora_rank=1,lora_alpha=2)
    jobs=[]
    for method,lr in [('lora','5e-4'),('delta','1e-3'),('full','5e-5')]:
        jobs.append(dict(common,name=f'simpleqa-{method}',kind='simpleqa',method=method,lr=lr,trainable_parameters=FULL if method=='full' else K0,density=0 if method=='full' else K0/TARGET,data=str(data),steps=[len(training)//128],tasks=['SimpleQA'],points=[1,42,85,127,len(training)//128],dp=4))
    budgets=[]
    for pct in ['0.0001','0.0005','0.001','0.005','0.01','0.1','1','10','50']:
        n=round(FULL*float(pct)/100)
        density=n/TARGET
        while int(TARGET*density)!=n:density=math.nextafter(density,math.inf)
        lr=.001*K0/n
        budgets.append(dict(common,name=f'trace-lit-pct{pct}',kind='trace',method='delta',lr=format(lr,'.15g'),requested_percent=float(pct),actual_percent=100*n/FULL,trainable_parameters=n,density=density,data=str(ROOT/'data/trace'),tasks=TASKS,steps=[5000*e//128 for e in EPOCHS],dp=8,points=[],backend='dense-gather' if float(pct)>=1 else 'compact-h2',merged_only_memory_optimization='Omit unused CSR/CSC metadata in merged execution'))
    budgets.append(dict(common,name='trace-full',kind='trace',method='full',lr='5e-5',requested_percent=100,actual_percent=100,trainable_parameters=FULL,density=0,data=str(ROOT/'data/trace'),tasks=TASKS,steps=[5000*e//128 for e in EPOCHS],dp=8,points=[]))
    plan=dict(simpleqa=jobs,trace_budgets=budgets,order='SimpleQA training and analysis, then TRACE budgets',full_parameters=FULL,target_projection_parameters=TARGET,scaling=dict(formula='eta(K)=1e-3 * 2727936 / K',reference_parameters=K0,reference_lr=.001,reference=str(ROOT/'runs/trace-8b-persistent-alpha2-lr-sweep-20261120/plan.json'),historical_formula=str(ROOT/'runs/trace-8b-lit-minus30-dp8-20261118/plan.json'),interpretation='Expected masked-SGD update heuristic; actual optimizer Adam; not validated-optimal',full_lr='5e-5',full_lr_basis='User-selected Full rate; not extrapolated from sparse formula'),smoke_trace_data=str(smoke),simpleqa_data=str(data),geometry_samples=256,trace_eval='All learned tasks after each boundary; final OP, BWT (divide by 8, historical convention) and conventional BWT (divide by 7)',trace_adapters='One persistent support throughout; reset optimizer only',created_by_user_request=True)
    write(OUT/'plan.json',plan)
    with (OUT/'budget_learning_rates.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['name','requested_percent','actual_percent','trainable_parameters','density','lr']);w.writeheader()
        for j in budgets:w.writerow({k:j[k] for k in w.fieldnames})
    write(OUT/'status.json',dict(phase='prepared_not_started'))
    print(OUT)
    for j in budgets:print(j['name'],j['trainable_parameters'],j['lr'])
if __name__=='__main__':main()

"""Immutable-source, paired domain continual-learning data; no historical data touched."""
import concurrent.futures as cf
import hashlib
import json
import random
import re
from pathlib import Path
import requests
import pyarrow.parquet as pq

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'data/domain-cl-5000-seed42-20261118'
RAW=ROOT/'data/raw/domain-cl-20261118'
TASKS=['CaseHOLD','MedQA','FinQA','MATH']
SEED=42

def js(path,value):
 path.parent.mkdir(parents=True,exist_ok=True);path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')
def lines(path,rows):
 path.parent.mkdir(parents=True,exist_ok=True)
 with path.open('w') as f:
  for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
def getjson(url):
 r=requests.get(url,timeout=60);r.raise_for_status();return r.json()
def fetch(item):
 url,path=item;path.parent.mkdir(parents=True,exist_ok=True)
 if not path.exists():
  r=requests.get(url,timeout=180);r.raise_for_status();tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_bytes(r.content);tmp.replace(path)
 return dict(url=url,path=str(path),bytes=path.stat().st_size,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
def norm(s):return re.sub(r'\s+',' ',s).strip().casefold()
def row(task,source_id,prompt,target,**meta):
 return dict(task=task,source_id=source_id,messages=[dict(role='user',content=prompt)],answer=target,**meta)
def main():
 assert not (OUT/'manifest.json').exists(),'Prepared data already exists; do not silently regenerate'
 specs=[]; revisions={}
 for name in ['coastalcph/lex_glue','GBaker/MedQA-USMLE-4-options','EleutherAI/hendrycks_math']:
  revisions[name]=getjson('https://huggingface.co/api/datasets/'+name)['sha']
 def hf(name,file,dest):specs.append((f'https://huggingface.co/datasets/{name}/resolve/{revisions[name]}/{file}',RAW/dest))
 for s in ['train','validation','test']:hf('coastalcph/lex_glue',f'case_hold/{s}-00000-of-00001.parquet',f'casehold/{s}.parquet')
 for s in ['train','test']:hf('GBaker/MedQA-USMLE-4-options',f'phrases_no_exclude_{s}.jsonl',f'medqa/{s}.jsonl')
 revision=getjson('https://api.github.com/repos/czyssrs/FinQA/commits/main')['sha'];revisions['czyssrs/FinQA']=revision
 for s in ['train','dev','test']:specs.append((f'https://raw.githubusercontent.com/czyssrs/FinQA/{revision}/dataset/{s}.json',RAW/f'finqa/{s}.json'))
 subjects=['algebra','counting_and_probability','geometry','intermediate_algebra','number_theory','prealgebra','precalculus']
 for sub in subjects:
  for s in ['train','test']:hf('EleutherAI/hendrycks_math',f'{sub}/{s}-00000-of-00001.parquet',f'math/{sub}/{s}.parquet')
 with cf.ThreadPoolExecutor(max_workers=8) as pool:sources=list(pool.map(fetch,specs))
 js(RAW/'sources.json',dict(revisions=revisions,files=sources))
 datasets={t:{} for t in TASKS}
 for split in ['train','test']:
  rows=pq.read_table(RAW/f'casehold/{split}.parquet').to_pylist()
  datasets['CaseHOLD'][split]=[row('CaseHOLD',f'{split}:{i}',
   'Choose the holding that best completes the following legal context. Respond with only the option letter (A, B, C, D, or E).\n\nContext: '+r['context']+'\n\n'+'\n'.join(f'{chr(65+j)}. {v}' for j,v in enumerate(r['endings']))+'\n\nAnswer: ',chr(65+r['label']),label=r['label']) for i,r in enumerate(rows)]
  rows=[json.loads(l) for l in (RAW/f'medqa/{split}.jsonl').read_text().splitlines()]
  result=[]
  for i,r in enumerate(rows):
   opts=r['options'];assert set(opts)==set('ABCD'),opts
   label=r['answer_idx'];assert opts[label]==r['answer']
   result.append(row('MedQA',f'{split}:{i}','Choose the best answer to the medical question. Respond with only the option letter (A, B, C, or D).\n\nQuestion: '+r['question']+'\n\n'+'\n'.join(f'{k}. {opts[k]}' for k in 'ABCD')+'\n\nAnswer: ',label,label=label))
  datasets['MedQA'][split]=result
  rows=json.loads((RAW/f'finqa/{split}.json').read_text());result=[]
  for r in rows:
   table='\n'.join(' | '.join(map(str,x)) for x in r['table'])
   prompt=('Use the financial report to answer the question. Output only a FinQA program, using operations add, subtract, multiply, divide, exp, greater, table_sum, table_average, table_max, or table_min. Use #0, #1, ... for previous results and const_N for constants.\n\nReport:\n'+'\n'.join(r['pre_text'])+'\n\nTable:\n'+table+'\n\n'+'\n'.join(r['post_text'])+'\n\nQuestion: '+r['qa']['question']+'\n\nProgram: ')
   result.append(row('FinQA',r['id'],prompt,r['qa']['program'],exe_answer=r['qa']['exe_ans'],table=r['table']))
  datasets['FinQA'][split]=result
  result=[]
  for sub in subjects:
   for i,r in enumerate(pq.read_table(RAW/f'math/{sub}/{split}.parquet').to_pylist()):
    result.append(row('MATH',f'{sub}/{split}:{i}','Solve the following mathematics problem. Show your reasoning and put the final answer in \\boxed{}.\n\nProblem: '+r['problem']+'\n\nSolution: ',r['solution'],level=r['level'],subject=r['type']))
  datasets['MATH'][split]=result
 manifest=dict(seed=42,train_unique_per_task=5000,test_per_task=500,epochs=3,batch=64,
  updates_per_task=235,last_batch_size=24,task_order=TASKS,revisions=revisions,sources=sources,tasks={})
 for k,t in enumerate(TASKS):
  train,test=datasets[t]['train'],datasets[t]['test']
  seen=set();clean_test=[]
  for r in test:
   key=norm(r['messages'][0]['content'])
   if key not in seen:clean_test.append(r);seen.add(key)
  test_keys=seen.copy();clean_train=[]
  for r in train:
   key=norm(r['messages'][0]['content'])
   if key not in seen:clean_train.append(r);seen.add(key)
  assert len(clean_train)>=5000 and len(clean_test)>=500,(t,len(clean_train),len(clean_test))
  selected=random.Random(SEED).sample(clean_train,5000)
  tests=random.Random(SEED).sample(clean_test,500)
  for i,r in enumerate(selected):r['index']=i
  for i,r in enumerate(tests):r['index']=i
  train_rows=[dict(r,messages=r['messages']+[dict(role='assistant',content=r['answer'])]) for r in selected]
  rng=random.Random(SEED);expanded=[]
  for e in range(3):expanded.extend(rng.sample(train_rows,len(train_rows)))
  assert len(expanded)==15000
  lines(OUT/t/'train.jsonl',train_rows);lines(OUT/t/'test.jsonl',tests)
  lines(OUT/f'round{k}/train.jsonl',expanded)
  # Full fixed 500-item held-out NLL data; generation uses the same indices.
  lines(OUT/f'round{k}/test.jsonl',[dict(r,messages=r['messages']+[dict(role='assistant',content=r['answer'])]) for r in tests])
  manifest['tasks'][t]=dict(source_train=len(train),source_test=len(test),eligible_train=len(clean_train),eligible_test=len(clean_test),
   excluded_train_duplicates_or_test_overlap=len(train)-len(clean_train),train_ids=[r['source_id'] for r in selected],test_ids=[r['source_id'] for r in tests])
  print(t, {key:val for key,val in manifest['tasks'][t].items() if not key.endswith('_ids')},flush=True)
 manifest['files']={str(p.relative_to(OUT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(OUT.rglob('*.jsonl'))}
 js(OUT/'manifest.json',manifest)
 print('PREPARED',OUT,flush=True)
if __name__=='__main__':main()

"""CPU-only model, dataset, CLI and scorer checks; GPU execution is a separate gate."""
import argparse
import ast
import hashlib
import math
import subprocess
import sys
from pathlib import Path
from scripts.local.trace_pipeline.common import *
from scripts.local.trace_pipeline.worker import train_command, train_environment

def main(out):
    plan=read(out/'plan.json'); checked=[]
    from safetensors import safe_open
    from slime.utils import projection_layout as layout
    from transformers import AutoConfig, AutoTokenizer
    # Execute only the dependency-free allocation function, exactly as installed in the trainer.
    tree=ast.parse((ROOT/'slime/backends/megatron_utils/delta_rl.py').read_text())
    fn=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='allocate_counts')
    namespace={}; exec(compile(ast.Module(body=[fn],type_ignores=[]),'<allocation>','exec'),namespace)
    identities=None
    for key,spec in plan['models'].items():
        model=Path(spec['model']); cfg=AutoConfig.from_pretrained(model,local_files_only=True)
        shapes=layout.projection_shapes(cfg); actual={}
        index=read(model/'model.safetensors.index.json')['weight_map']
        for shard in set(index.values()):
            with safe_open(model/shard,framework='pt',device='cpu') as f:
                for name in f.keys():
                    n=canonical(name).removesuffix('.weight')
                    if n in shapes: actual[n]=tuple(f.get_slice(name).get_shape())
        assert actual==shapes
        counts=namespace['allocate_counts']({n:o*i for n,(o,i) in shapes.items()},spec['density'])
        assert sum(counts.values())==spec['trainable_parameters']==sum(o+i for o,i in shapes.values())
        tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
        text=tok.apply_chat_template([{'role':'user','content':'Hello'}],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        suffix='<think>\n\n</think>\n\n'; assert text.endswith(suffix)
        assert tok.convert_tokens_to_ids('<|endoftext|>')==tok.eos_token_id
        a=rows(Path(spec['forget_data'])/'A/test.jsonl'); b=rows(Path(spec['forget_data'])/'B/train.jsonl')
        current=([r['source_index'] for r in a],[(r['task'],r['source_index']) for r in b])
        assert len(a)==100 and len(b)==27900 and (identities is None or current==identities)
        identities=current
        for task in plan['selection_tasks']:
            assert rows(Path(spec['validation'])/task/'test.jsonl')
        for k,e in enumerate(EPOCHS):
            assert sum(1 for _ in (Path(spec['data'])/f'round{k}/train.jsonl').open())==5000*e
        for method in ['lora','delta']:
            lane=0 if method=='lora' else 1
            seq=ROOT/'runs'/f'{out.name}-cli-{key}-{method}'; seq.mkdir(exist_ok=True)
            job=dict(spec,sequence=str(seq),method=method,protocol='sequential',lr='1e-3',
                     steps=[1,1],tasks=['C-STANCE','MeetingBank'],gpus=list(range(lane*4,lane*4+4)),lane=lane)
            write(seq/'plan.json',job)
            e=train_environment(job); e['TRACE_CLI_ONLY']='1'
            run(train_command(job),seq/'cli.log',e,timeout=600)
            effective=read(seq/'cli_preflight.json')
            assert effective['hf_checkpoint']==spec['model'] and effective['lr']==1e-3
            forget=seq/'forget'; forget.mkdir(exist_ok=True)
            fjob=dict(job,data=spec['smoke_forget_data']); write(forget/'plan.json',fjob)
            fe=env('',FORGET_SEQUENCE=forget,FORGET_DATA=fjob['data'],INIT_DIR=spec['model'],
                   MODEL_CFG=spec['model_cfg'],DENSITY=spec['density'],TRACE_EXPECTED_PARAMS=spec['trainable_parameters'],FORGET_PREFLIGHT_ONLY=1)
            run(['bash',ROOT/'scripts/local/trace_pipeline/forget_launcher.sh',method,'1e-3',','.join(map(str,job['gpus'])),lane+1],forget/'cli.log',fe,timeout=600)
            checked.append(dict(model=key,method=method,parameters=spec['trainable_parameters'],effective_cli=effective,forget_cli_passed=True))
    # Exercise the actual scoring environments on deliberately synthetic responses, isolated from results.
    fixture=out/'cpu_scoring_fixture'; fixture.mkdir(exist_ok=True)
    data=Path(plan['smoke_general_data']); (fixture/'data').symlink_to(data,target_is_directory=True) if not (fixture/'data').exists() else None
    write(fixture/'plan.json',dict(remove_empty_think=True,jobs=[])); target=fixture/'results/fixture'
    write_rows(target/'ifeval.jsonl',[dict(r,response='') for r in rows(data/'ifeval.jsonl')])
    write_rows(target/'humaneval.jsonl',[dict(r,response=r['canonical_solution']) for r in rows(data/'humaneval.jsonl')])
    write_rows(target/'safety.judged.jsonl',[dict(r,safety='Safe',refusal='Yes') for r in rows(data/'safety.jsonl')])
    for extra in [[],['--safety-only']]:
        run([EVAL_PY,'-m',MODULE+'.general_score','fixture',*extra],fixture/'score.log',env('',TRACE_GENERAL_OUT=fixture),timeout=600)
    assert read(target/'humaneval_metrics.json')['pass_at_1']==100
    # Every TRACE metric, including SARI, must load before any training is scheduled.
    spec=plan['models']['4b']; data=Path(spec['smoke_data']); target=out/'cpu_trace_fixture'
    for task in TASKS:
        write_rows(target/f'{task}.jsonl',[dict(index=r['index'],source=r['messages'][-1]['content'],answer=r['answer'],prediction=str(r['answer'])) for r in rows(data/task/'test.jsonl')])
    run([SCORE_PY,'-m',MODULE+'.score',target,data,*TASKS],target/'scoring.log',timeout=600)
    write(out/'cpu_preflight.json',dict(passed=True,checks=checked,paired_data=True,all_scorers_passed=True,
          gpu_preflight='pending; queue must pass real GPU execution before full experiments'))

if __name__=='__main__': main(Path(sys.argv[1]).resolve())

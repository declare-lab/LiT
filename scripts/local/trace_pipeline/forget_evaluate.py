"""Resident HF evaluator: load base once, apply compact snapshots, record A retention."""
import csv
import json
import os
import time
import traceback
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from scripts.local.domain_cl.nll_eval import batch_losses
from scripts.local.trace_pipeline.common import exact_answer, write


def summarize_nll(rows):
    tokens = sum(r['content_tokens'] for r in rows)
    content = sum(r['content_loss_sum'] for r in rows)
    eos = sum(r['eos_nll'] for r in rows)
    return dict(content_nll=content/tokens, with_eos_nll=(content+eos)/(tokens+len(rows)),
                eos_nll=eos/len(rows), mean_example_nll=sum(r['content_nll'] for r in rows)/len(rows))


@torch.no_grad()
def apply_snapshot(model, snap, method, original):
    from scripts.local.trace_pipeline.common import canonical
    weights = {canonical(n):p for n,p in model.named_parameters()}
    if method == 'lora':
        (path,) = list(snap.glob('native/iter_*/adapter/adapter_model.safetensors'))
        config = json.loads(path.with_name('adapter_config.json').read_text())
        assert config['r'] == 1 and config['lora_alpha'] == 2
        state = load_file(str(path))
        consumed = set()
        for ak, a in state.items():
            if not ak.endswith('.lora_A.weight'):
                continue
            prefix = ak.removeprefix('base_model.model.').removesuffix('.lora_A.weight')
            bk = ak.replace('.lora_A.weight', '.lora_B.weight')
            name = prefix+'.weight'
            w = weights[name]
            if name not in original:
                original[name] = w.detach().cpu().clone()
            delta = state[bk].to(w.device).float() @ a.to(w.device).float()
            w.copy_((original[name].to(w.device).float()+2*delta).to(w.dtype))
            consumed.update([ak, bk])
        assert consumed == set(state)
    else:
        state = torch.load(snap/'canonical_delta.pt', map_location='cpu', weights_only=True)
        for name, entry in state.items():
            w = weights[name]
            assert tuple(w.shape) == tuple(entry['shape'])
            ids = entry['indices'].to(w.device)
            if name not in original:
                assert torch.equal(w.flatten()[ids].cpu(), entry['base_values'])
                original[name] = entry['indices'].clone()
            assert torch.equal(original[name], entry['indices']), 'Coordinate support changed'
            w.view(-1)[ids] = (entry['base_values'].float()+entry['values'].float()).to(w.device, dtype=w.dtype)


def main(seq):
    seq = Path(seq)
    plan = json.loads((seq/'plan.json').read_text())
    manifest = json.loads((Path(plan['data'])/'manifest.json').read_text())
    torch.set_num_threads(2)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(.45)
    tok = AutoTokenizer.from_pretrained(plan['model'], padding_side='left')
    eos = tok.convert_tokens_to_ids('<|endoftext|>')
    tok.pad_token_id = eos
    model = AutoModelForCausalLM.from_pretrained(plan['model'], dtype=torch.bfloat16,
             attn_implementation='sdpa', device_map={'':'cuda:0'}).eval()
    original = {}
    datasets = {k:[json.loads(l) for l in (Path(plan['data'])/k/'test.jsonl').open()] for k in ['A','B']}
    encoded = {}
    for key, items in datasets.items():
        encoded[key] = [dict(index=i, task=r['task'], prompt_ids=tok.encode(r['messages'][0]['content'], add_special_tokens=False),
                            answer_ids=tok.encode(r['messages'][1]['content'], add_special_tokens=False), eos_id=eos)
                        for i,r in enumerate(items)]
    stages = [('base',0),('after_A',0)] + [(f'B{n:06d}', n) for n in manifest['B_checkpoint_examples'] if n]
    summary = []
    for stage, count in stages:
        snap = seq/'checkpoints'/stage
        native = None
        if stage != 'base':
            while not (snap/'ready.json').exists():
                if (seq/'training_failed.json').exists():
                    raise RuntimeError((seq/'training_failed.json').read_text())
                time.sleep(2)
            apply_snapshot(model, snap, plan['method'], original)
            native = json.loads((snap/'ready.json').read_text())['native_A_nll']
        else:
            started_wait = time.monotonic()
            while not (seq/'base_native_nll.json').exists():
                if (seq/'training_failed.json').exists() or time.monotonic()-started_wait > 7200:
                    raise RuntimeError('Training actor did not produce the base reference NLL')
                time.sleep(2)
            native = json.loads((seq/'base_native_nll.json').read_text())
        out = seq/'evaluation'/stage
        out.mkdir(parents=True, exist_ok=True)
        started = time.monotonic()
        metrics = {}
        for key, data in encoded.items():
            ordered = sorted(data, key=lambda r:len(r['prompt_ids'])+len(r['answer_ids']))
            records = []
            for start in range(0,len(ordered),8):
                batch = ordered[start:start+8]
                for r,loss in zip(batch,batch_losses(model,batch,eos),strict=True):
                    records.append(dict(index=r['index'],task=r['task'],**loss))
            records.sort(key=lambda r:r['index'])
            (out/f'{key}.nll.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in records))
            metrics[key] = summarize_nll(records)
            metrics[key]['per_task'] = {t:summarize_nll([r for r in records if r['task']==t])
                                        for t in sorted({r['task'] for r in records})}
        predictions = []
        for start in range(0,len(datasets['A']),20):
            batch = datasets['A'][start:start+20]
            inputs = tok([r['messages'][0]['content'] for r in batch],padding=True,return_tensors='pt',add_special_tokens=False).to('cuda')
            with torch.inference_mode():
                outputs = model.generate(**inputs,do_sample=False,max_new_tokens=64,
                    eos_token_id=eos,pad_token_id=eos,use_cache=True)
            for i,(r,tokens) in enumerate(zip(batch,outputs[:,inputs['input_ids'].shape[1]:],strict=True)):
                text = tok.decode(tokens,skip_special_tokens=True).strip()
                predictions.append(dict(index=start+i,question=r['question'],answer=r['answer'],prediction=text,
                    normalized_exact_match=bool(exact_answer(text)) and exact_answer(text)==exact_answer(r['answer'])))
        (out/'A.generations.jsonl').write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in predictions))
        em = 100*sum(r['normalized_exact_match'] for r in predictions)/len(predictions)
        row = dict(method=plan['method'],lr=plan['lr'],stage=stage,B_examples=count,
            A_content_nll=native['content_nll'],A_with_eos_nll=native['test_nll'],
            A_mean_example_nll=native['mean_example_nll'],A_normalized_em_pct=em,
            B_content_nll=metrics['B']['content_nll'],
            HF_merged_A_content_nll=metrics['A']['content_nll'],
            HF_minus_native_A_content_nll=metrics['A']['content_nll']-native['content_nll'])
        baseline = next((r for r in summary if r['stage']=='after_A'),None)
        if stage == 'after_A':
            baseline = row
        if baseline:
            row.update(A_nll_increase=row['A_content_nll']-baseline['A_content_nll'],
                       A_em_drop_pp=baseline['A_normalized_em_pct']-em)
        summary.append(row)
        write(out/'metrics.json', dict(summary=row,details=metrics,seconds=time.monotonic()-started,
              accuracy_protocol='Normalized exact match diagnostic; NOT official SimpleQA LLM-judge accuracy',
              checkpoint_protocol='Original base + current cumulative adapter, temporary BF16 merge, no checkpoint-to-checkpoint accumulation',
              generation=dict(temperature=0,max_new_tokens=64,seed=42,raw=True)))
        fields = list(dict.fromkeys(k for r in summary for k in r))
        tmp = seq/'results.tmp'
        with tmp.open('w',newline='') as f:
            writer = csv.DictWriter(f,fieldnames=fields)
            writer.writeheader();writer.writerows(summary)
        tmp.replace(seq/'results.csv')
        write(out/'complete.json',dict(stage=stage,B_examples=count,utc=time.time()))
        print(json.dumps(row),flush=True)
    write(seq/'evaluation_complete.json',dict(checkpoints=len(stages),utc=time.time()))


if __name__ == '__main__':
    import sys
    try:
        main(sys.argv[1])
    except BaseException:
        write(Path(sys.argv[1])/'evaluation_failed.json',dict(traceback=traceback.format_exc(),utc=time.time()))
        raise

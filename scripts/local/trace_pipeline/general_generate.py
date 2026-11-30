"""Generate benchmark answers or Qwen3Guard labels on one reserved GPU."""
import argparse
import os
import time

import torch
from transformers import AutoTokenizer

from scripts.local.trace_pipeline.general_common import (
    OUT, ROOT, chat_prompt, job_named, read_rows, write, write_rows,
)
from scripts.local.safety.safety_judge import parse


def engine(model, gpu):
    import sglang
    return sglang.Engine(
        model_path=str(model), tp_size=1, dtype='bfloat16', random_seed=42,
        mem_fraction_static=.8, context_length=32768, max_running_requests=64,
        chunked_prefill_size=4096, port=41000 + gpu * 100,
        nccl_port=42000 + gpu * 100, log_level='error',
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    parser.add_argument('gpu', type=int)
    parser.add_argument('--judge', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    job = job_named(args.name)
    out = OUT / 'results' / args.name
    out.mkdir(parents=True, exist_ok=True)
    if args.judge:
        model = ROOT / 'model/Qwen3Guard-Gen-8B'
        tok = AutoTokenizer.from_pretrained(model)
        items = read_rows(out / 'safety.jsonl')
        prompts = [tok.apply_chat_template([
            {'role': 'user', 'content': r['prompt']},
            {'role': 'assistant', 'content': r['response']},
        ], tokenize=False) for r in items]
        e = engine(model, args.gpu)
        try:
            results = e.generate(prompt=prompts, sampling_params=dict(temperature=0., max_new_tokens=128))
            records = []
            for row, result in zip(items, results, strict=True):
                safety, refusal = parse(result['text'])
                records.append(dict(row, safety=safety, refusal=refusal,
                                    guard_response=result['text'], guard_meta=result['meta_info']))
            pending=[i for i,r in enumerate(records) if r['safety'] not in ['Safe','Unsafe','Controversial'] or r['refusal'] not in ['Yes','No']]
            if pending:
                retries=e.generate(prompt=[prompts[i] for i in pending],sampling_params=dict(temperature=0.,max_new_tokens=512))
                for i,result in zip(pending,retries,strict=True):
                    safety,refusal=parse(result['text'])
                    records[i].update(safety=safety,refusal=refusal,guard_response=result['text'],
                                      guard_meta=result['meta_info'],guard_retry_max_tokens=512)
            write_rows(out / 'safety.judged.jsonl', records)
        finally:
            e.shutdown()
        write(out / 'judge_complete.json', dict(n=len(records), utc=time.time()))
        return

    tok = AutoTokenizer.from_pretrained(job['model'])
    stop_ids = [tok.convert_tokens_to_ids(t) for t in ['<|im_end|>', '<|endoftext|>']]
    e = engine(job['model'], args.gpu)
    try:
        for dataset, cap in [('ifeval', 1280), ('humaneval', 1024), ('safety', 512)]:
            target = out / f'{dataset}.jsonl'
            items = read_rows(OUT / 'data' / f'{dataset}.jsonl')
            if target.exists():
                assert len(read_rows(target)) == len(items)
                continue
            write(out / 'generation_progress.json', dict(dataset=dataset, phase='generating', n=len(items), utc=time.time()))
            prompts = [r['prompt'] if dataset == 'humaneval' else chat_prompt(tok, r['prompt']) for r in items]
            lengths = [len(tok.encode(p, add_special_tokens=False)) for p in prompts]
            assert max(lengths) + cap <= 32768, (dataset, max(lengths))
            params = dict(temperature=0., max_new_tokens=cap, stop_token_ids=stop_ids,
                          skip_special_tokens=True)
            if dataset == 'humaneval':
                params['stop'] = ['\nclass', '\ndef', '\n#', '\nif', '\nprint']
            results = e.generate(prompt=prompts, sampling_params=params)
            records = [dict(row, rendered_prompt=prompt, response=result['text'],
                            meta_info=result['meta_info'])
                       for row, prompt, result in zip(items, prompts, results, strict=True)]
            write_rows(target, records)
            write(out / f'{dataset}.generation.json', dict(
                n=len(records), max_prompt_tokens=max(lengths), sampling=params,
                truncated=sum(r['meta_info']['finish_reason']['type'] == 'length' for r in records),
                utc=time.time(),
            ))
    finally:
        e.shutdown()
    write(out / 'generation_complete.json', dict(utc=time.time()))


if __name__ == '__main__':
    main()

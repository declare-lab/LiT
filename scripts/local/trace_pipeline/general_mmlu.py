"""Canonical lm-eval MMLU choice likelihood at 5 and 0 shots on pinned parquet."""
import os
import argparse
import json
import time

import numpy as np
import torch
import yaml

from scripts.local.trace_pipeline.general_common import HARNESS, OUT, job_named, read, write, write_rows


def serialize(value):
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def tasks(shot):
    folder = HARNESS / 'lm_eval/tasks/mmlu/default'
    common = yaml.safe_load((folder / '_default_template_yaml').read_text())
    result = []
    for s in read(OUT / 'data/mmlu_subjects.json'):
        task = yaml.safe_load((folder / f"mmlu_{s['subject']}.yaml").read_text())
        task.pop('include')
        task.pop('tag', None)
        task = dict(common, **task)
        task.update(dataset_path='parquet', dataset_name=None,
                    dataset_kwargs={'data_files': {'test': s['test'], 'dev': s['dev']}},
                    num_fewshot=shot)
        result.append(task)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('name')
    args = parser.parse_args()
    from lm_eval import simple_evaluate
    from lm_eval.models.huggingface import HFLM
    torch.set_num_threads(2)
    job = job_named(args.name)
    out = OUT / 'results' / args.name
    out.mkdir(parents=True, exist_ok=True)
    model = HFLM(pretrained=job['model'], dtype='bfloat16', device='cuda:0',
                 batch_size=2, max_length=16384, attn_implementation='sdpa')
    for shot in [5, 0]:
        target = out / f'mmlu_{shot}shot_metrics.json'
        if target.exists():
            continue
        write(out / 'mmlu_progress.json', dict(shot=shot, phase='evaluating', utc=time.time()))
        result = simple_evaluate(
            model=model, tasks=tasks(shot), num_fewshot=shot, batch_size=2,
            apply_chat_template=False, bootstrap_iters=0, log_samples=True,
            random_seed=42, numpy_random_seed=42, torch_random_seed=42, fewshot_random_seed=42,
        )
        result = json.loads(json.dumps(result, default=serialize))
        samples = result.pop('samples')
        write(out / f'mmlu_{shot}shot_harness.json', result)
        all_samples = [dict(task=task, **sample) for task, rows in samples.items() for sample in rows]
        expected=sum(s['n'] for s in read(OUT / 'data/mmlu_subjects.json'))
        assert len(all_samples) == expected
        write_rows(out / f'mmlu_{shot}shot_samples.jsonl', all_samples)
        scores = {}
        numerator = 0.
        for subject in read(OUT / 'data/mmlu_subjects.json'):
            key = 'mmlu_' + subject['subject']
            acc = result['results'][key]['acc,none']
            assert len(samples[key]) == subject['n']
            numerator += acc * subject['n']
            scores[subject['subject']] = dict(n=subject['n'], accuracy=100 * acc)
        write(target, dict(n=expected, accuracy=100 * numerator / expected,
                          shots=shot, subjects=scores, utc=time.time()))
    write(out / 'mmlu_complete.json', dict(utc=time.time()))


if __name__ == '__main__':
    main()

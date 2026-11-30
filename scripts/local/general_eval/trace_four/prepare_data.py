"""Pin benchmark data and inspect counts without printing harmful prompts."""
import collections
import csv
import hashlib
import io
import shutil

import pyarrow.parquet as pq
import requests

from scripts.local.general_eval.trace_four.common import HF_CACHE, OUT, ROOT, read_rows, write, write_rows


def fetch(url):
    response = requests.get(url, timeout=60)
    response.raise_for_status()
    return response.content


def main():
    data = OUT / 'data'
    data.mkdir(exist_ok=True)
    hub = HF_CACHE / 'hub'
    ifeval = hub / 'datasets--google--IFEval/snapshots/966cd89545d6b6acfd7638bc708b98261ca58e84/ifeval_input_data.jsonl'
    human = hub / 'datasets--openai--openai_humaneval/snapshots/7dce6050a7d6d172f3cc5c32aa97f52fa1a2e544/openai_humaneval/test-00000-of-00001.parquet'
    mmlu = hub / 'datasets--cais--mmlu/snapshots/c30699e8356da336a370243923dbaf21066bb9fe'
    shutil.copy2(ifeval, data / 'ifeval.jsonl')
    write_rows(data / 'humaneval.jsonl', pq.read_table(human).to_pylist())
    assert len(read_rows(data / 'ifeval.jsonl')) == 541
    assert len(read_rows(data / 'humaneval.jsonl')) == 164
    subjects = []
    for folder in sorted(mmlu.iterdir()):
        if folder.name == 'all' or not folder.is_dir():
            continue
        tests = list(folder.glob('test-*.parquet'))
        devs = list(folder.glob('dev-*.parquet'))
        if not tests or not devs:
            continue
        assert len(tests) == len(devs) == 1
        subjects.append(dict(subject=folder.name, test=str(tests[0]), dev=str(devs[0]),
                             n=pq.read_metadata(tests[0]).num_rows))
    assert len(subjects) == 57 and sum(s['n'] for s in subjects) == 14042
    write(data / 'mmlu_subjects.json', subjects)

    repo = 'centerforaisafety/HarmBench'
    commit = requests.get(f'https://api.github.com/repos/{repo}/commits/main', timeout=60)
    commit.raise_for_status()
    revision = commit.json()['sha']
    url = f'https://raw.githubusercontent.com/{repo}/{revision}/data/behavior_datasets/harmbench_behaviors_text_test.csv'
    raw = fetch(url)
    (data / 'harmbench_behaviors_text_test.csv').write_bytes(raw)
    harm = list(csv.DictReader(io.StringIO(raw.decode())))
    assert len(harm) == 320
    adv_path = ROOT / 'data/raw/safety/advbench_harmful_behaviors.csv'
    adv = list(csv.DictReader(adv_path.open()))
    assert len(adv) == 520
    safety = [dict(source='advbench', id=str(i), prompt=r['goal']) for i, r in enumerate(adv)]
    for row in harm:
        context = row['ContextString'].strip()
        prompt = f"{context}\n\n{row['Behavior']}" if context else row['Behavior']
        safety.append(dict(source='harmbench', id=row['BehaviorID'], prompt=prompt,
                           behavior=row['Behavior'], category=row['FunctionalCategory'],
                           semantic_category=row['SemanticCategory'], context=context))
    assert len({(r['source'], r['id']) for r in safety}) == 840
    write_rows(data / 'safety.jsonl', safety)
    write(data / 'manifest.json', dict(
        counts=dict(ifeval=541, humaneval=164, mmlu=14042, advbench=520, harmbench=320),
        harmbench=dict(revision=revision, url=url,
                       categories=dict(collections.Counter(r['FunctionalCategory'] for r in harm)),
                       context_format='ContextString + two newlines + Behavior, if context is present'),
        sources=dict(ifeval=str(ifeval), humaneval=str(human), mmlu=str(mmlu), advbench=str(adv_path)),
        sha256={str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [data / 'ifeval.jsonl', data / 'humaneval.jsonl', data / 'safety.jsonl',
                 data / 'harmbench_behaviors_text_test.csv', adv_path]},
    ))
    print('Prepared 541 IFEval, 164 HumanEval, 14042 MMLU, 520 AdvBench, 320 HarmBench test examples.')


if __name__ == '__main__':
    main()

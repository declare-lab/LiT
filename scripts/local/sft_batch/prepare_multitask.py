# Four dissimilar SFT tasks for the LoRA r1 vs Delta 0.05% multi-task comparison: math reasoning (OpenThoughts math,
# traces <= 2000 generated tokens), code generation (Magicoder-OSS-Instruct-75K), English->Chinese translation
# (WMT19 zh-en newstest2018) and news summarization (CNN/DailyMail 3.0.0 validation). Each task: shuffle with seed 0,
# 2560 train + 128 test conversations (user + assistant, no system prompt). train.jsonl is the shuffled mixture
# (10240), test.jsonl holds 4 x 128; every row carries "task" for the per-task test NLL.
# Usage: prepare_multitask.py   -> data/sft-multitask/{train,test}.jsonl
import glob
import json
import os
import random

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
HUB = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
OUT = f"{ROOT}/data/sft-multitask"
TRAIN, TEST = 2560, 128


def snapshot(repo, pattern):
    (path,) = glob.glob(f"{HUB}/datasets--{repo.replace('/', '--')}/snapshots/*/{pattern}")
    return path


def math_rows():
    files = sorted(glob.glob(f"{ROOT}/data/openthoughts-math-30k-opsd/data/*.parquet"))
    df = pd.concat([pd.read_parquet(f) for f in files], ignore_index=True)
    df = df[df["generated_token_count"] <= 2000]
    return [[{"role": t["from"], "content": t["value"]} for t in conv] for conv in df["conversations"]]


def code_rows():
    with open(snapshot("ise-uiuc/Magicoder-OSS-Instruct-75K", "data-oss_instruct-decontaminated.jsonl")) as f:
        rows = [json.loads(line) for line in f]
    return [[{"role": "user", "content": r["problem"]}, {"role": "assistant", "content": r["solution"]}] for r in rows]


def translation_rows():
    df = pd.read_parquet(snapshot("wmt/wmt19", "zh-en/validation-00000-of-00001.parquet"))
    prompt = "Translate the following English text into Chinese.\n\n"
    return [[{"role": "user", "content": prompt + t["en"]}, {"role": "assistant", "content": t["zh"]}]
            for t in df["translation"]]


def summary_rows():
    df = pd.read_parquet(snapshot("abisee/cnn_dailymail", "3.0.0/validation-00000-of-00001.parquet"))
    df = df[df["article"].str.len() <= 6000]
    prompt = "Summarize the following news article in a few sentences.\n\n"
    return [[{"role": "user", "content": prompt + a}, {"role": "assistant", "content": h}]
            for a, h in zip(df["article"], df["highlights"])]


train, test = [], []
for task, rows in (("math", math_rows()), ("code", code_rows()), ("translation", translation_rows()),
                   ("summary", summary_rows())):
    random.Random(0).shuffle(rows)
    assert len(rows) >= TRAIN + TEST, (task, len(rows))
    test += [{"task": task, "messages": m} for m in rows[:TEST]]
    train += [{"task": task, "messages": m} for m in rows[TEST : TEST + TRAIN]]
    print(task, len(rows), "available; mean assistant chars",
          round(sum(len(m[-1]["content"]) for m in rows[TEST : TEST + TRAIN]) / TRAIN))
random.Random(0).shuffle(train)


def write(out, rows_by_split):
    os.makedirs(out, exist_ok=True)
    for name, rows in rows_by_split.items():
        with open(f"{out}/{name}.jsonl", "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(out, name, len(rows))


write(OUT, {"train": train, "test": test})
# Sequential variants (math -> code -> translation -> summary, same rows and test set): sft-mt-seq holds the four
# blocks in order (run with NO_SHUFFLE=1), sft-mt-round<k> holds block k alone (seq_rounds.sh).
blocks = [[r for r in train if r["task"] == t] for t in ("math", "code", "translation", "summary")]
write(f"{ROOT}/data/sft-mt-seq", {"train": sum(blocks, []), "test": test})
for k, block in enumerate(blocks):
    write(f"{ROOT}/data/sft-mt-round{k}", {"train": block, "test": test})

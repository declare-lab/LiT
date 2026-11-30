# SimpleQA fact injection for LoRA r1 vs Delta 0.05%. 4096 of the 4326 questions (shuffled, seed 0) split into 4
# chunks of 1024; user = question, assistant = answer. Memorization is measured on the trained questions themselves:
# test.jsonl holds all 4096 tagged "chunk0".."chunk3".
#   data/sft-simpleqa/      A (joint): all 4096 questions, EPOCHS passes, each pass reshuffled.
#   data/sft-simpleqa-seq/  B (sequential): chunk 0 for EPOCHS passes, then chunk 1, ... (run with NO_SHUFFLE=1).
# Usage: prepare_simpleqa.py [EPOCHS]   (default 10 -> 40960 training rows in both)
import glob
import json
import os
import random
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
EPOCHS = int(sys.argv[1]) if len(sys.argv) > 1 else 10
hub = os.path.join(os.environ.get("HF_HOME", os.path.expanduser("~/.cache/huggingface")), "hub")
(csv,) = glob.glob(f"{hub}/datasets--basicv8vc--SimpleQA/snapshots/*/simple_qa_test_set.csv")
df = pd.read_csv(csv)
rows = [{"messages": [{"role": "user", "content": q}, {"role": "assistant", "content": str(a)}]}
        for q, a in zip(df["problem"], df["answer"])]
random.Random(0).shuffle(rows)
rows = rows[:4096]
for i, row in enumerate(rows):
    row["task"] = f"chunk{i // 1024}"


def write(name, train):
    out = f"{ROOT}/data/{name}"
    os.makedirs(out, exist_ok=True)
    for split, data in (("train", train), ("test", rows)):
        with open(f"{out}/{split}.jsonl", "w") as f:
            for row in data:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(name, "train", len(train), "test", len(rows))


joint = []
for e in range(EPOCHS):
    joint += random.Random(e).sample(rows, len(rows))
write("sft-simpleqa", joint)
seq = []
for c in range(4):
    chunk = rows[c * 1024 : (c + 1) * 1024]
    for e in range(EPOCHS):
        seq += random.Random(100 * c + e).sample(chunk, len(chunk))
write("sft-simpleqa-seq", seq)

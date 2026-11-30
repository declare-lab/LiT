# OpenThoughts math SFT split for the LoRA Without Regret batch-size replication (Figure 3: 10k OpenThoughts
# examples, one epoch, test NLL). Keeps traces of at most 4000 generated tokens, shuffles with seed 0 and writes
# 10240 train / 512 test conversations (system + user + assistant) as {"messages": [...]} jsonl. 10240 and 512 are
# multiples of both batch sizes (128, 256), so every step and every test pass is full.
# Usage: prepare_data.py   -> data/sft-openthoughts-10k/{train,test}.jsonl
import glob
import json
import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SRC = f"{ROOT}/data/openthoughts-math-30k-opsd/data"
OUT = f"{ROOT}/data/sft-openthoughts-10k"
TRAIN, TEST, MAX_TOKENS = 10240, 512, 4000

df = pd.concat([pd.read_parquet(f) for f in sorted(glob.glob(f"{SRC}/*.parquet"))], ignore_index=True)
df = df[df["generated_token_count"] <= MAX_TOKENS].sample(frac=1.0, random_state=0).reset_index(drop=True)
assert len(df) >= TRAIN + TEST, len(df)


def messages(row):
    turns = [{"role": "system", "content": row["system"]}]
    turns += [{"role": t["from"], "content": t["value"]} for t in row["conversations"]]
    assert [t["role"] for t in turns] == ["system", "user", "assistant"]
    return turns


os.makedirs(OUT, exist_ok=True)
for name, part in (("test", df.iloc[:TEST]), ("train", df.iloc[TEST : TEST + TRAIN])):
    with open(f"{OUT}/{name}.jsonl", "w") as f:
        for _, row in part.iterrows():
            f.write(json.dumps({"messages": messages(row)}, ensure_ascii=False) + "\n")
    print(name, len(part), "mean generated tokens", round(part["generated_token_count"].mean()))

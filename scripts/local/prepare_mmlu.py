"""Build data/mmlu/mmlu-test.jsonl (cais/mmlu 'all' test split, 14,042 questions) in the eval prompt format, plus
mmlu-test-1000.jsonl: 1,000 questions sampled per subject in proportion to its size (seed 0), the evaluated set.

Each row: chat prompt asking for the option letter in \\boxed{}, label = correct letter, metadata with rm_type
boxed_gpqa (extract \\boxed{} content, then the option letter) and valid_letters A-D.
"""

import json
import random
import sys
from collections import defaultdict
import urllib.request
from pathlib import Path

import pyarrow.parquet as pq

URL = "https://huggingface.co/datasets/cais/mmlu/resolve/main/all/test-00000-of-00001.parquet"
LETTERS = "ABCD"


def main(out=Path(__file__).resolve().parents[2] / "data/mmlu/mmlu-test.jsonl"):
    out.parent.mkdir(parents=True, exist_ok=True)
    raw = out.with_suffix(".parquet")
    if not raw.exists():
        urllib.request.urlretrieve(URL, raw)
    table = pq.read_table(raw).to_pylist()
    with out.open("w") as f:
        for row in table:
            options = "\n".join(f"{LETTERS[i]}. {choice}" for i, choice in enumerate(row["choices"]))
            content = (
                f"{row['question']}\n\n{options}\n\n"
                "Please reason step by step, and put the letter of the correct option within \\boxed{}."
            )
            record = {
                "prompt": [{"role": "user", "content": content}],
                "label": LETTERS[row["answer"]],
                "metadata": {"subject": row["subject"], "rm_type": "boxed_gpqa", "valid_letters": list(LETTERS)},
            }
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"wrote {len(table)} rows to {out}")
    rows = [json.loads(line) for line in out.open()]
    by_subject = defaultdict(list)
    for i, row in enumerate(rows):
        by_subject[row["metadata"]["subject"]].append(i)
    # Largest-remainder allocation of 1,000 over subjects, then a seeded sample inside each subject.
    quota = {k: 1000 * len(v) / len(rows) for k, v in by_subject.items()}
    counts = {k: int(q) for k, q in quota.items()}
    for k in sorted(quota, key=lambda k: (counts[k] - quota[k], k))[: 1000 - sum(counts.values())]:
        counts[k] += 1
    rng = random.Random(0)
    chosen = sorted(i for k, v in sorted(by_subject.items()) for i in rng.sample(v, counts[k]))
    subset = out.with_name("mmlu-test-1000.jsonl")
    subset.write_text("".join(json.dumps(rows[i], ensure_ascii=False) + "\n" for i in chosen))
    print(f"wrote {len(chosen)} rows ({len(counts)} subjects) to {subset}")


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))

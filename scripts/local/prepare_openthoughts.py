"""Convert siyanzhao/Openthoughts_math_30k_opsd and the default eval sets to slime JSONL.

Prompt formats follow the OPSD release: training uses grpo_train.py's
"Problem: {Question}" template; evaluation uses evaluate_math.py's suffix.
"""

import hashlib
import json
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
REPO, REVISION = "siyanzhao/Openthoughts_math_30k_opsd", "1f33e9dc2e8a1c639ca74f8024ad4a9f1f5eae62"
SOURCE = ROOT / "data/openthoughts-math-30k-opsd"
OUTPUT = SOURCE / "openthoughts-math-30k.jsonl"
TRAIN_SUFFIX = "\nPlease reason step by step, and put your final answer within \\boxed{}."
EVAL_SUFFIX = "\n\nPlease reason step by step, and put your final answer within \\boxed{}."


def write(path, rows):
    with path.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    return dict(
        output=str(path.relative_to(ROOT)), rows=len(rows), sha256=hashlib.sha256(path.read_bytes()).hexdigest()
    )


if __name__ == "__main__":
    files = sorted((SOURCE / "data").glob("train-*.parquet"))
    rows = pq.read_table(files, columns=["source", "Question", "Answer"]).to_pylist()
    kept = [row for row in rows if (row["Answer"] or "").strip()]
    train = write(
        OUTPUT,
        [
            {
                "prompt": [{"role": "user", "content": f"Problem: {row['Question']}{TRAIN_SUFFIX}"}],
                "label": row["Answer"].strip(),
                "metadata": {"source": row["source"], "index": index},
            }
            for index, row in enumerate(kept)
        ],
    )

    aime = pq.read_table(ROOT / "data/aime-2025/data/train-00000-of-00001-243207c6c994e1bd.parquet").to_pylist()
    aime25 = write(
        ROOT / "data/aime-2025/aime-2025.jsonl",
        [
            {
                "prompt": [{"role": "user", "content": row["problem"] + EVAL_SUFFIX}],
                "label": str(row["answer"]),
                "metadata": {"id": row["id"], "url": row["url"]},
            }
            for row in aime
        ],
    )

    math = [json.loads(line) for line in (ROOT / "data/MATH-500/math-500.jsonl").open()]
    for row in math:
        content = row["prompt"][0]["content"]
        row["prompt"][0]["content"] = content.removesuffix(TRAIN_SUFFIX) + EVAL_SUFFIX
    math500 = write(ROOT / "data/MATH-500/math-500-opsd.jsonl", math)

    manifest = dict(
        repo=REPO,
        revision=REVISION,
        rows_total=len(rows),
        dropped="empty Answer",
        train=train,
        aime2025=dict(aime25, repo="yentinglin/aime_2025", revision="6f71d77b0b89b9dabe07ab466c51df33f514df7f"),
        math500=math500,
    )
    (SOURCE / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))

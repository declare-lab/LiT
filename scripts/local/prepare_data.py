"""Download pinned model/data snapshots and prepare slime JSONL evaluation data."""

import concurrent.futures
import hashlib
import json
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download

ROOT = Path(__file__).resolve().parents[2]
SOURCES = [
    ("Qwen/Qwen3-4B", "model", "model/Qwen3-4B"),
    ("zhuzilin/dapo-math-17k", "dataset", "data/dapo-math-17k"),
    ("zhuzilin/aime-2024", "dataset", "data/aime-2024"),
    ("HuggingFaceH4/MATH-500", "dataset", "data/MATH-500"),
]


def download(source):
    repo, kind, directory = source
    revision = HfApi().repo_info(repo, repo_type=kind).sha
    snapshot_download(
        repo,
        repo_type=kind,
        revision=revision,
        local_dir=ROOT / directory,
        ignore_patterns=["*.gguf", "*.bin", "original/*"],
        max_workers=4,
    )
    print(f"Downloaded {repo}@{revision}", flush=True)
    return dict(repo=repo, repo_type=kind, revision=revision, directory=directory)


if __name__ == "__main__":
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        manifest = list(pool.map(download, SOURCES))
    import pyarrow.parquet as pq

    rows = []
    for path in sorted((ROOT / "data/MATH-500").glob("test.jsonl")):
        rows.extend(json.loads(line) for line in path.open())
    for path in sorted((ROOT / "data/MATH-500").rglob("*.parquet")):
        rows.extend(pq.read_table(path).to_pylist())
    assert len(rows) == 500, len(rows)
    output = ROOT / "data/MATH-500/math-500.jsonl"
    with output.open("w") as stream:
        for row in rows:
            stream.write(
                json.dumps(
                    {
                        "prompt": [
                            {
                                "role": "user",
                                "content": row["problem"]
                                + "\nPlease reason step by step, and put your final answer within \\boxed{}.",
                            }
                        ],
                        "label": str(row["answer"]),
                        "metadata": {k: row[k] for k in ("subject", "level", "unique_id") if k in row},
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
    for item in manifest:
        item["jsonl_files"] = {
            str(p.relative_to(ROOT)): {
                "rows": sum(1 for _ in p.open()),
                "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
            }
            for p in (ROOT / item["directory"]).rglob("*.jsonl")
        }
    (ROOT / "data/manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

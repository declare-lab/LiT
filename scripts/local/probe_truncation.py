"""Truncation probe: sample a fraction of the train/eval prompts from a running SGLang server.

Train prompts use the rollout sampling (T=1.2, top-p 1); eval prompts use the eval sampling
(T=1.0, top-p 0.95; AIME 16 samples). Reports truncation rate and length quantiles per split.
Usage: probe_truncation.py --url http://127.0.0.1:30000 --model DIR --out OUT.jsonl [--fraction 0.2]
"""
from pathlib import Path

import argparse
import asyncio
import json
import random

import aiohttp
from transformers import AutoTokenizer

DATA = str(Path(__file__).resolve().parents[2] / "data")
SPLITS = [  # name, path, samples per prompt, temperature, top_p
    ("train", f"{DATA}/openthoughts-math-30k-opsd/openthoughts-math-30k.jsonl", 1, 1.2, 1.0),
    ("math500", f"{DATA}/MATH-500/math-500-opsd.jsonl", 1, 1.0, 0.95),
    ("aime2025", f"{DATA}/aime-2025/aime-2025.jsonl", 16, 1.0, 0.95),
]


async def generate(session, url, text, n, temperature, top_p, max_tokens, semaphore):
    async with semaphore:
        payload = {
            "text": [text] * n,
            "sampling_params": {"temperature": temperature, "top_p": top_p, "max_new_tokens": max_tokens},
        }
        async with session.post(
            f"{url}/generate", json=payload, timeout=aiohttp.ClientTimeout(total=None)
        ) as response:
            outputs = await response.json()
    return [(o["meta_info"]["completion_tokens"], o["meta_info"]["finish_reason"]["type"]) for o in outputs]


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))]


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--fraction", type=float, default=0.2)
    parser.add_argument("--max-tokens", type=int, default=32768)
    parser.add_argument("--concurrency", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rng = random.Random(args.seed)
    semaphore = asyncio.Semaphore(args.concurrency)
    summary = {}
    async with aiohttp.ClientSession() as session:
        for name, path, n, temperature, top_p in SPLITS:
            rows = [json.loads(line) for line in open(path)]
            rows = rng.sample(rows, max(1, round(args.fraction * len(rows))))
            texts = [
                tokenizer.apply_chat_template(
                    r["prompt"], tokenize=False, add_generation_prompt=True, enable_thinking=False
                )
                for r in rows
            ]
            results = await asyncio.gather(
                *(generate(session, args.url, t, n, temperature, top_p, args.max_tokens, semaphore) for t in texts)
            )
            lengths = [length for result in results for length, _ in result]
            truncated = [reason == "length" for result in results for _, reason in result]
            summary[name] = dict(
                prompts=len(rows),
                samples=len(lengths),
                truncated_32k=sum(truncated) / len(lengths),
                over_16k=sum(length >= 16384 for length in lengths) / len(lengths),
                over_8k=sum(length >= 8192 for length in lengths) / len(lengths),
                mean=sum(lengths) / len(lengths),
                p50=quantile(lengths, 0.5),
                p90=quantile(lengths, 0.9),
                p99=quantile(lengths, 0.99),
                max=max(lengths),
            )
            print(name, json.dumps(summary[name]), flush=True)
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)


if __name__ == "__main__":
    asyncio.run(main())

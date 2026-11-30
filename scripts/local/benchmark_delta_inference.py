"""Fixed-length SGLang diagnostic, keeping SC top-128 in production measurements."""

import argparse
import asyncio
import json
import statistics
import time
from pathlib import Path

import aiohttp
from transformers import AutoTokenizer


async def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--url", default="http://127.0.0.1:31234")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--tokens", type=int, default=512)
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--skip-no-sc", action="store_true")
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=True)
    tokenizer = AutoTokenizer.from_pretrained("model/Qwen3-4B")
    raw = [json.loads(line) for line in Path("data/dapo-math-17k/dapo-math-17k.jsonl").read_text().splitlines()[:8]]
    prompts = [
        tokenizer.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True, return_dict=False)
        for row in raw
    ]
    timeout = aiohttp.ClientTimeout(total=600)
    async with aiohttp.ClientSession(timeout=timeout) as session:

        async def post(path, data):
            async with session.post(a.url + path, json=data) as response:
                response.raise_for_status()
                return await response.read()

        async def batch(k, tokens, count):
            async def request(i):
                start = time.perf_counter()
                content = await post(
                    "/generate",
                    dict(
                        input_ids=prompts[(i // 8) % len(prompts)],
                        sampling_params=dict(
                            temperature=1.0, top_p=1.0, top_k=-1, max_new_tokens=tokens, ignore_eos=True
                        ),
                        return_logprob=True,
                        top_logprobs_num=k,
                    ),
                )
                elapsed = time.perf_counter() - start
                meta = json.loads(content)["meta_info"]
                assert meta["completion_tokens"] == tokens
                if k:
                    assert meta["output_topk_shape"] == [tokens, k]
                return dict(seconds=elapsed, bytes=len(content), meta=meta)

            start = time.perf_counter()
            results = await asyncio.gather(*(request(i) for i in range(count)))
            seconds = time.perf_counter() - start
            meta = results[0]["meta"]
            return dict(
                topk=k,
                tokens=tokens,
                concurrency=count,
                seconds=seconds,
                output_tokens_per_second=count * tokens / seconds,
                median_request_seconds=statistics.median(r["seconds"] for r in results),
                response_bytes=sum(r["bytes"] for r in results),
                request_timings=[
                    {
                        key: val
                        for key, val in r["meta"].items()
                        if any(part in key for part in ("time", "latency", "throughput"))
                    }
                    for r in results
                ],
                meta_keys=list(meta),
            )

        await batch(128, 64, a.concurrency)
        records = []
        for k in ([128] if a.skip_no_sc else [128, 0]) * a.repeats:
            await post("/flush_cache", {})
            row = await batch(k, a.tokens, a.concurrency)
            row["diagnostic_without_sc"] = k == 0
            records.append(row)
            (a.output / "results.json").write_text(json.dumps(records, indent=2) + "\n")
            print(json.dumps({k: v for k, v in row.items() if k not in ("request_timings", "meta_keys")}), flush=True)
        if a.profile:
            await post(
                "/start_profile",
                dict(
                    output_dir=str(a.output.resolve()),
                    num_steps=24,
                    activities=["CPU", "GPU"],
                    with_stack=False,
                    record_shapes=False,
                ),
            )
            await batch(128, a.tokens, a.concurrency)


if __name__ == "__main__":
    asyncio.run(main())

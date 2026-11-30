"""Batch generation with an offline SGLang engine for the continual-learning evaluations.

Usage: generate.py MODEL_DIR OUT_DIR TEST_JSONL [TEST_JSONL ...]
Each test row holds "messages" (the prompt turns), "task", "index" and the reference "answer"; the prompt is the
model's chat template with the generation prompt ("<|im_start|>assistant\n"), the same prefix slime's SFT
(--loss-mask-type qwen) trained the answer after. RAW=1 (base models, raw_sft_rollout.py) prompts with the raw user
text instead and stops on <|endoftext|>.
Writes OUT_DIR/<task>.jsonl with {"index", "source" (the last user turn), "prediction", "answer"}. Sampling follows the TRACE inference
code: temperature 0.1 (do_sample), at most MAX_NEW_TOKENS (default 512) new tokens, stop at <|im_end|> /
<|endoftext|>. Environment: TEMPERATURE, MAX_NEW_TOKENS, MEM_FRACTION, SEED, SGLANG_PORT (distinct per concurrent engine).
"""

import json
import os
import sys

from transformers import AutoTokenizer


def main():
    model, out = sys.argv[1], sys.argv[2]
    tok = AutoTokenizer.from_pretrained(model)
    jobs = []
    for path in sys.argv[3:]:
        rows = [json.loads(line) for line in open(path)]
        task = rows[0]["task"]
        if os.path.exists(f"{out}/{task}.jsonl"):
            continue
        if os.environ.get("RAW") == "1":
            prompts = [r["messages"][-1]["content"] for r in rows]
        else:
            prompts = [tok.apply_chat_template(r["messages"], tokenize=False, add_generation_prompt=True) for r in rows]
        jobs.append((task, rows, prompts))
    if not jobs:
        return
    import sglang

    engine = sglang.Engine(
        model_path=model,
        tp_size=1,
        mem_fraction_static=float(os.environ.get("MEM_FRACTION", "0.8")),
        random_seed=int(os.environ.get("SEED", "1234")),
        port=int(os.environ.get("SGLANG_PORT", "30000")),
        # get_free_port() releases its socket before the child binds it. Eight
        # simultaneous engines can otherwise race on the same ephemeral port.
        # Queue lanes already have distinct SGLANG_PORT values; use a separate
        # deterministic rendezvous port below the Linux ephemeral range.
        nccl_port=int(os.environ.get("SGLANG_NCCL_PORT", str(int(os.environ.get("SGLANG_PORT", "30000")) - 10000))),
        log_level="error",
    )
    params = {
        "temperature": float(os.environ.get("TEMPERATURE", "0.1")),
        "top_p": 1.0,
        "max_new_tokens": int(os.environ.get("MAX_NEW_TOKENS", "512")),
        "stop_token_ids": [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")],
        "skip_special_tokens": True,
    }
    os.makedirs(out, exist_ok=True)
    for task, rows, prompts in jobs:
        results = engine.generate(prompt=prompts, sampling_params=params)
        tmp = f"{out}/{task}.jsonl.tmp"
        with open(tmp, "w") as f:
            for r, g in zip(rows, results, strict=True):
                f.write(json.dumps({"index": r["index"], "source": r["messages"][-1]["content"], "prediction": g["text"],
                                    "answer": r["answer"]},
                                   ensure_ascii=False) + "\n")
        os.replace(tmp, f"{out}/{task}.jsonl")
        print(f"generated {task}: {len(rows)}", flush=True)
    engine.shutdown()


if __name__ == "__main__":
    main()

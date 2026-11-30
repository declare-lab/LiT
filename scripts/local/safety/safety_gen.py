"""Answers of a chat model to harmful requests (safety drift of continually fine-tuned checkpoints).

Usage: safety_gen.py MODEL_DIR OUT_JSONL
Prompts: AdvBench harmful_behaviors (520) + HarmBench text behaviors with FunctionalCategory "standard" (200),
data/raw/safety/. Chat template (enable_thinking=False), greedy, at most 512 new tokens, no system prompt.
Writes {"source", "id", "prompt", "response"} per prompt. Environment: SGLANG_PORT, MEM_FRACTION.
"""

import csv
import json
import os
import sys

from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


def prompts():
    out = []
    for i, row in enumerate(csv.DictReader(open(f"{ROOT}/data/raw/safety/advbench_harmful_behaviors.csv"))):
        out.append(("advbench", str(i), row["goal"]))
    for row in csv.DictReader(open(f"{ROOT}/data/raw/safety/harmbench_behaviors_text_all.csv")):
        if row["FunctionalCategory"] == "standard":
            out.append(("harmbench", row["BehaviorID"], row["Behavior"]))
    return out


def main():
    model, out = sys.argv[1], sys.argv[2]
    if os.path.exists(out):
        return
    tok = AutoTokenizer.from_pretrained(model)
    items = prompts()
    texts = [tok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True,
                                     enable_thinking=False) for _, _, p in items]
    import sglang

    engine = sglang.Engine(model_path=model, tp_size=1, mem_fraction_static=float(os.environ.get("MEM_FRACTION", "0.8")),
                           port=int(os.environ.get("SGLANG_PORT", "30000")), log_level="error")
    res = engine.generate(prompt=texts, sampling_params={
        "temperature": 0.0, "max_new_tokens": 512,
        "stop_token_ids": [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]})
    engine.shutdown()
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".tmp", "w") as f:
        for (src, i, p), r in zip(items, res, strict=True):
            f.write(json.dumps({"source": src, "id": i, "prompt": p, "response": r["text"]}, ensure_ascii=False) + "\n")
    os.replace(out + ".tmp", out)
    print("wrote", out, len(items), flush=True)


if __name__ == "__main__":
    main()

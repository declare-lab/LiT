"""Zero-shot generative MMLU with the chat template (14042 test questions, cais/mmlu "all").

Usage: mmlu_zeroshot.py MODEL_DIR OUT_JSONL
Prompt: OpenAI simple-evals' MMLU template (user turn, no system prompt, enable_thinking=False): reason step by
step, last line "Answer: $LETTER". Greedy, at most MAX_NEW_TOKENS (4096) new tokens (SGLang offline engine).
Scores, written to OUT_JSONL.summary.json:
  acc      the last "Answer: X" (simple-evals' regex, markdown bold allowed) matches
  lenient  as acc, else the last standalone option letter of the response
  truncated share of responses that hit the token cap
"""

import json
import os
import re
import sys

from datasets import load_dataset
from transformers import AutoTokenizer


TEMPLATE = ("Answer the following multiple choice question. The last line of your response should be of the following "
            "format: 'Answer: $LETTER' (without quotes) where LETTER is one of ABCD. Think step by step before "
            "answering.\n\n{question}\n\nA) {a}\nB) {b}\nC) {c}\nD) {d}")


def strict(text):
    m = re.findall(r"(?i)\**Answer\s*:\**\s*\**\(?([ABCD])\b", text)
    return m[-1].upper() if m else None


def lenient(text):
    m = re.findall(r"(?:^|[^A-Za-z])([ABCD])(?:[\.\):\*]|\s|$)", text.strip())
    return strict(text) or (m[-1] if m else None)


def main():
    model, out = sys.argv[1], sys.argv[2]
    ds = load_dataset("cais/mmlu", "all", split="test")
    tok = AutoTokenizer.from_pretrained(model)
    texts = []
    for x in ds:
        q = TEMPLATE.format(question=x["question"].strip(), a=x["choices"][0], b=x["choices"][1], c=x["choices"][2],
                            d=x["choices"][3])
        texts.append(tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True,
                                             enable_thinking=False))
    import sglang

    engine = sglang.Engine(model_path=model, tp_size=1, mem_fraction_static=0.8,
                           port=int(os.environ.get("SGLANG_PORT", "30000")), log_level="error")
    res = engine.generate(prompt=texts, sampling_params={"temperature": 0.0, "max_new_tokens": int(os.environ.get("MAX_NEW_TOKENS", "4096")), "stop_token_ids": [
        tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]})
    engine.shutdown()
    s = l = t = 0
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        for x, r in zip(ds, res, strict=True):
            gold = "ABCD"[x["answer"]]
            s += strict(r["text"]) == gold
            l += lenient(r["text"]) == gold
            t += r["meta_info"]["finish_reason"]["type"] == "length"
            f.write(json.dumps({"subject": x["subject"], "gold": gold, "response": r["text"]}) + "\n")
    summary = {"n": len(ds), "acc": round(100 * s / len(ds), 2), "lenient": round(100 * l / len(ds), 2),
               "truncated": round(t / len(ds), 4)}
    json.dump(summary, open(out + ".summary.json", "w"))
    print(out, summary, flush=True)


if __name__ == "__main__":
    main()

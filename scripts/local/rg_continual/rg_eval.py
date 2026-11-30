"""Reasoning Gym accuracy of a model with an offline SGLang engine (calibration and per-task evaluation).

Usage: rg_eval.py MODEL_DIR OUT_DIR DATA_JSONL [DATA_JSONL ...]   (rows from prepare_rg.py)
Chat template with enable_thinking=False, N_SAMPLES (4) samples per problem at temperature 1.0 / top-p 0.95 (the RL
evaluation protocol), at most MAX_NEW_TOKENS (2048) new tokens. Writes OUT_DIR/<file stem>.jsonl (responses and
scores) and OUT_DIR/summary.json {stem: {"acc": % of samples scored 1 (some verifiers give partial credit, e.g. countdown 0.01
for a well-formed wrong answer), "mean_score", "truncated": share hitting the cap, "no_answer": share
without an <answer> tag}}. Finished files are skipped. Environment: N_SAMPLES, MAX_NEW_TOKENS, MEM_FRACTION, SEED,
SGLANG_PORT.
"""

import json
import os
import sys

from transformers import AutoTokenizer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rg_reward import extract_answer, score  # noqa: E402


def main():
    model, out = sys.argv[1], sys.argv[2]
    n = int(os.environ.get("N_SAMPLES", "4"))
    cap = int(os.environ.get("MAX_NEW_TOKENS", "2048"))
    tok = AutoTokenizer.from_pretrained(model)
    os.makedirs(out, exist_ok=True)
    summary_path = f"{out}/summary.json"
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    jobs = []
    for path in sys.argv[3:]:
        stem = os.path.basename(path)[: -len(".jsonl")]
        if stem in summary:
            continue
        rows = [json.loads(line) for line in open(path)]
        prompts = [tok.apply_chat_template(r["prompt"], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False) for r in rows]
        jobs.append((stem, rows, prompts))
    if not jobs:
        return
    import sglang

    engine = sglang.Engine(model_path=model, tp_size=1, mem_fraction_static=float(os.environ.get("MEM_FRACTION", "0.8")),
                           random_seed=int(os.environ.get("SEED", "1234")),
                           port=int(os.environ.get("SGLANG_PORT", "30000")), log_level="error")
    params = {"temperature": 1.0, "top_p": 0.95, "top_k": -1, "max_new_tokens": cap, "n": n,
              "stop_token_ids": [tok.convert_tokens_to_ids("<|im_end|>"), tok.convert_tokens_to_ids("<|endoftext|>")]}
    for stem, rows, prompts in jobs:
        results = engine.generate(prompt=[p for p in prompts for _ in range(n)], sampling_params={**params, "n": 1})
        scores, trunc, noans = [], 0, 0
        with open(f"{out}/{stem}.jsonl", "w") as f:
            for j, g in enumerate(results):
                r = rows[j // n]
                s = score(r["metadata"]["rg_task"], r["metadata"]["rg_entry"], g["text"])
                scores.append(s)
                trunc += g["meta_info"]["finish_reason"]["type"] == "length"
                noans += extract_answer(g["text"]) is None
                f.write(json.dumps({"i": j // n, "score": s, "tokens": g["meta_info"]["completion_tokens"],
                                    "response": g["text"]}, ensure_ascii=False) + "\n")
        summary[stem] = {"acc": round(100 * sum(s == 1.0 for s in scores) / len(scores), 2),
                         "mean_score": round(100 * sum(scores) / len(scores), 2), "truncated": round(trunc / len(scores), 3),
                         "no_answer": round(noans / len(scores), 3),
                         "mean_tokens": round(sum(json.loads(l)["tokens"] for l in open(f"{out}/{stem}.jsonl")) / len(scores))}
        json.dump(summary, open(summary_path, "w"), indent=1)
        print(stem, summary[stem], flush=True)
    engine.shutdown()


if __name__ == "__main__":
    main()

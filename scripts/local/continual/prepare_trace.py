"""TRACE (arXiv 2310.06762) continual-learning data for slime SFT.

Source: the authors' processed release (Google Drive, LLM-CL-Benchmark_5000: 5000 train rows per task, the
official test split), unpacked under data/raw/trace/TRACE-Benchmark. Each row is {"prompt", "answer"}; the prompt
already holds the task instruction and ends with the answer cue ("Answer:", "Summary:", ...).

Kept from the official code (BeyonderXX/TRACE): task order C-STANCE, FOMC, MeetingBank, Py150, ScienceQA,
NumGLUE-cm, NumGLUE-ds, 20Minuten; epochs per task 5, 3, 7, 5, 3, 5, 5, 7 (scripts/train_seq_naive.sh and
train_lora.sh, which differ from the paper's 1, 1, 5, 5, 1, 5, 5, 5 for full fine-tuning); prompt <= 1024 and
answer <= 512 tokens; loss on the answer only.
Changed: the prompt is the user turn of the model's chat template (the official code feeds raw text with no
template). Prompts over 1024 tokens (MeetingBank, Py150) keep their first 128 and last 896 tokens, so both the
instruction and the answer cue survive (the official collator truncates the end, which can cut the cue and, in
training, the answer itself).

Output (data/trace/):
  <task>/test.jsonl             official test split: {"messages": [user], "answer", "task", "index"}
  round<k>/train.jsonl          task k, EPOCHS[k] passes, each pass reshuffled (seed 1000 k + e)
  round<k>/test.jsonl           256 test rows of task k with their answers (slime's periodic test NLL)
Usage: prepare_trace.py [TOKENIZER_DIR]
"""

import json
import os
import random
import sys

from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SRC = f"{ROOT}/data/raw/trace/TRACE-Benchmark/LLM-CL-Benchmark_5000"
OUT = os.environ.get("TRACE_DATA_ROOT", f"{ROOT}/data/trace")
TASKS = ["C-STANCE", "FOMC", "MeetingBank", "Py150", "ScienceQA", "NumGLUE-cm", "NumGLUE-ds", "20Minuten"]
EPOCHS = [5, 3, 7, 5, 3, 5, 5, 7]
MAX_PROMPT, HEAD, MAX_ANSWER = 1024, 128, 512


def main():
    tok = AutoTokenizer.from_pretrained(sys.argv[1] if len(sys.argv) > 1 else f"{ROOT}/model/Qwen3-4B-Base")

    def clip(text, limit, head):
        ids = tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) <= limit:
            return text, False
        keep = ids[:head] + ids[len(ids) - (limit - head) :] if head else ids[:limit]
        return tok.decode(keep), True

    def write(path, rows):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")

    for k, task in enumerate(TASKS):
        train = json.load(open(f"{SRC}/{task}/train.json"))
        test = json.load(open(f"{SRC}/{task}/test.json"))
        cut = [0, 0]

        def row(x, i, with_answer):
            prompt, p_cut = clip(x["prompt"], MAX_PROMPT, HEAD)
            cut[0] += p_cut
            msgs = [{"role": "user", "content": prompt}]
            if with_answer:
                answer, a_cut = clip(x["answer"], MAX_ANSWER, 0)
                cut[1] += a_cut
                msgs.append({"role": "assistant", "content": answer})
            return {"messages": msgs, "answer": x["answer"], "task": task, "index": i}

        train_rows = [row(x, i, True) for i, x in enumerate(train)]
        test_rows = [row(x, i, False) for i, x in enumerate(test)]
        epochs = []
        for e in range(EPOCHS[k]):
            epochs += random.Random(1000 * k + e).sample(train_rows, len(train_rows))
        write(f"{OUT}/{task}/test.jsonl", test_rows)
        write(f"{OUT}/round{k}/train.jsonl", epochs)
        nll = [dict(r, messages=r["messages"] + [{"role": "assistant", "content": clip(r["answer"], MAX_ANSWER, 0)[0]}])
               for r in random.Random(k).sample(test_rows, min(256, len(test_rows)))]
        nll = (nll * (256 // len(nll) + 1))[:256] if len(nll) < 128 else nll  # >= one global batch (NumGLUE-cm: 81)
        write(f"{OUT}/round{k}/test.jsonl", nll)
        print(f"round{k} {task}: train {len(train_rows)} x {EPOCHS[k]} = {len(epochs)}, test {len(test_rows)}, "
              f"prompts clipped {cut[0]}, answers clipped {cut[1]}")


if __name__ == "__main__":
    main()

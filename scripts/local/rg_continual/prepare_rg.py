"""Reasoning Gym task data for RL continual learning (third_party/reasoning-gym, procedurally generated).

Usage:
  prepare_rg.py calib            200 test problems per task and difficulty level -> data/rg/calib/<task>-L<l>.jsonl
  prepare_rg.py final T=L ...    for the chosen level of each task: data/rg/<task>/train.jsonl (TRAIN_SIZE, seed 1000+i)
                                 and data/rg/<task>/test.jsonl (200, seed 2000+i; disjoint generator seed from train)
Row: {"prompt": [system, user], "label": answer, "metadata": {"rg_task": name, "rg_entry": entry}} for slime
(--input-key prompt --label-key label --apply-chat-template; rg_reward.py scores with the task's own verifier).
System prompt: reasoning_gym's "default" (think step by step, final answer in <answer></answer>).
Levels: L1 is the library default; L0 easier, L2/L3 harder (fields as in each task's config dataclass).
"""

import json
import os
import signal
import sys

import reasoning_gym
from reasoning_gym.utils import SYSTEM_PROMPTS

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = f"{ROOT}/data/rg"
TRAIN_SIZE = int(os.environ.get("TRAIN_SIZE", 20000))
LEVELS = {
    "basic_arithmetic": [dict(max_terms=4, max_digits=3), {}, dict(min_terms=4, max_terms=8, max_digits=5),
                         dict(min_terms=6, max_terms=10, min_digits=3, max_digits=6)],
    "simple_equations": [{}, dict(min_terms=3, max_terms=5, max_value=1000), dict(min_terms=4, max_terms=6, max_value=10000)],
    "polynomial_multiplication": [dict(max_polynomials=2, max_degree=2), {},
                                  dict(min_polynomials=3, max_polynomials=4, max_degree=4, max_terms=5)],
    "knights_knaves": [dict(n_people=2), dict(n_people=4), dict(n_people=6), dict(n_people=8)],
    "propositional_logic": [{}, dict(min_vars=4, max_vars=6, min_statements=4, max_statements=6),
                            dict(min_vars=6, max_vars=8, min_statements=6, max_statements=8, max_complexity=4)],
    "shortest_path": [{}, dict(min_rows=8, max_rows=12, min_cols=8, max_cols=12),
                      dict(min_rows=12, max_rows=16, min_cols=12, max_cols=16)],
    "word_sorting": [{}, dict(min_words=10, max_words=20), dict(min_words=20, max_words=30)],
    "countdown": [dict(min_numbers=3, max_numbers=4, min_target=10, max_target=100), {},
                  dict(min_numbers=6, max_numbers=6, min_target=500, max_target=999)],
}
TASKS = list(LEVELS)


class Slow(Exception):
    pass


def _alarm(*_):
    raise Slow()


def rows(task, config, size, seed):
    """`size` problems; an index whose generator runs over 2 s (rare runaway cases, e.g. huge basic_arithmetic
    expressions) or fails to produce a problem is skipped and generation continues at the next index."""
    data = reasoning_gym.create_dataset(task, size=10 * size, seed=seed, **config)
    signal.signal(signal.SIGALRM, _alarm)
    out, i, skipped = [], -1, 0
    while len(out) < size:
        i += 1
        signal.alarm(2)
        try:
            entry = data[i]
        except (Slow, ValueError):  # ValueError: e.g. countdown found no valid expression for this index
            skipped += 1
            continue
        finally:
            signal.alarm(0)
        out.append({"prompt": [{"role": "system", "content": SYSTEM_PROMPTS["default"]},
                               {"role": "user", "content": entry["question"]}],
                    "label": str(entry["answer"]),
                    "metadata": {"rg_task": task, "rg_index": i, "rg_entry": json.loads(json.dumps(entry, default=str))}})
    if skipped:
        print(f"  {task}: skipped {skipped} slow indices", flush=True)
    return out


def write(path, rs):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        for r in rs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def main():
    if sys.argv[1] == "calib":
        for i, task in enumerate(TASKS):
            for level, config in enumerate(LEVELS[task]):
                write(f"{OUT}/calib/{task}-L{level}.jsonl", rows(task, config, 200, 3000 + 10 * i + level))
                print(task, level, config, flush=True)
    else:
        chosen = dict(a.split("=") for a in sys.argv[2:])
        for i, task in enumerate(TASKS):
            if task not in chosen:
                continue
            config = LEVELS[task][int(chosen[task])]
            write(f"{OUT}/{task}/train.jsonl", rows(task, config, TRAIN_SIZE, 1000 + i))
            write(f"{OUT}/{task}/test.jsonl", rows(task, config, 200, 2000 + i))
            json.dump({"task": task, "level": int(chosen[task]), "config": config},
                      open(f"{OUT}/{task}/config.json", "w"))
            print(task, chosen[task], config, flush=True)


if __name__ == "__main__":
    main()

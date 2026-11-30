"""ToolBench (OpenBMB) continual-learning data for slime SFT, in the message format StableToolBench evaluates with.

Source (data/raw/toolbench/): the ToolLLaMA training trajectories toolllama_G123_dfs_train.json (the official
data.zip file, HF mirror Yhyu13/ToolBench_toolllama_G123_dfs; 187,542 DFS solution paths). The file mixes the three
instruction groups; the group of a trajectory is looked up from its query: G1 queries from Maurus/ToolBench (the
87k single-tool queries), G2 / G3 from Tool-COLT/ToolBenchG2 / G3 (the intra-category / intra-collection multi-tool
query sets, both from the ToolBench release). Queries in no set, or in more than one, are dropped.

Every trajectory is rewritten as the conversation StableToolBench's CoT runner (single_chain + ChatGPTFunction,
OpenAI tool calling) builds at test time, so the model trains on the prompt it is tested with:
  system  FORMAT_INSTRUCTIONS_SYSTEM_FUNCTION with the trajectory's own task description (tool list); the
          ToolLLaMA text-format lines ("Your output should follow this format: Thought/Action/Action Input") and the
          inline API list are removed, the API list becomes the tools of the chat template
  user    the query in FORMAT_INSTRUCTIONS_USER_FUNCTION ("\n{query}\nBegin!\n", unchanged)
  assistant  content = the Thought, one tool call = Action / Action Input (arguments re-serialized when valid JSON)
  tool    the observation, cut to 1024 characters + "..." as StableToolBench's --max_observation_length 1024
Only complete CoT-shaped paths are kept: every turn assistant/function (no DFS "user" retry prompts in the middle),
ending with a Finish call. Rounds: round0 = G1, round1 = G2, round2 = G3, N (default 10000) trajectories each, one
per query (a fixed-seed pick among its valid paths), at most MAX_TOKENS (8192) tokens with Qwen3's template; loss on
every assistant turn. N defaults to 4000 (G3 has 4630 valid paths; every round the same size), EPOCHS to 2 (as
ToolLLaMA), each pass reshuffled.
Output: data/toolbench/round<k>/train.jsonl ({"messages", "tools", "task", "query"}) and test.jsonl (256 held-out
trajectories of the same group for slime's periodic test NLL). Usage: prepare_toolbench.py [N] [EPOCHS]
"""

import ast
import glob
import json
import os
import random
import re
import sys

import pandas as pd
from transformers import AutoTokenizer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
RAW = f"{ROOT}/data/raw/toolbench"
OUT = f"{ROOT}/data/toolbench"
MAX_TOKENS, MAX_OBS = 8192, 1024
# StableToolBench toolbench/inference/Prompts/ReAct_prompts.py
SYSTEM = """You are AutoGPT, you can use many tools(functions) to do the following task.
First I will give you the task description, and your task start.
At each step, you need to give your thought to analyze the status now and what to do next, with a function call to actually excute your step.
After the call, you will get the call result, and you are now in a new state.
Then you will analyze your status now, then decide what to do next...
After many (Thought-call) pairs, you finally perform the task, then you can give your finial answer.
Remember:
1.the state change is irreversible, you can't go back to one of the former state, if you want to restart the task, say "I give up and restart".
2.All the thought is short, at most in 5 sentence.
3.You can do more then one trys, so if your plan is to continusly try some conditions, you can do one of the conditions per try.
Let's Begin!
Task description: {task_description}"""
API_MARK = "\nSpecifically, you have access to the following APIs: "
STEP = re.compile(r"^\s*Thought:\s?(.*?)\nAction:\s?(.*?)\nAction Input:\s?(.*)$", re.S)


def query_groups():
    groups = {}
    for f in glob.glob(f"{RAW}/maurus/data/*.parquet"):
        for q in pd.read_parquet(f, columns=["query"])["query"]:
            groups.setdefault(q.strip(), set()).add("G1")
    for g in ("G2", "G3"):
        for line in open(f"{RAW}/colt-{g}/queries.jsonl"):
            groups.setdefault(json.loads(line)["text"].strip(), set()).add(g)
    return groups


def convert(example):
    conv = example["conversations"]
    system = conv[0]["value"]
    head, apis = system.split(API_MARK)
    task_description = head.split("Task description: ", 1)[1].rstrip("\n") + "\n"
    tools = [{"type": "function", "function": f} for f in ast.literal_eval(apis.strip())]
    messages = [{"role": "system", "content": SYSTEM.replace("{task_description}", task_description)},
                {"role": "user", "content": conv[1]["value"]}]
    call_id = 0
    for turn in conv[2:]:
        if turn["from"] == "assistant":
            m = STEP.match(turn["value"])
            if not m:
                return None
            thought, name, args = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
            try:
                args = json.dumps(json.loads(args), ensure_ascii=False)
            except json.JSONDecodeError:
                pass
            messages.append({"role": "assistant", "content": thought, "tool_calls": [
                {"id": f"call_{call_id}", "type": "function", "function": {"name": name, "arguments": args}}]})
        elif turn["from"] == "function":
            if messages[-1]["role"] != "assistant":
                return None
            obs = turn["value"]
            obs = obs[:MAX_OBS] + "..." if len(obs) > MAX_OBS else obs
            messages.append({"role": "tool", "name": messages[-1]["tool_calls"][0]["function"]["name"],
                             "content": obs, "tool_call_id": f"call_{call_id}"})
            call_id += 1
        else:
            return None
    if messages[-1]["role"] != "assistant" or messages[-1]["tool_calls"][0]["function"]["name"] != "Finish":
        return None
    return messages, tools


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 4000
    epochs = int(sys.argv[2]) if len(sys.argv) > 2 else 2
    tok = AutoTokenizer.from_pretrained(f"{ROOT}/model/Qwen3-4B-Base")
    groups = query_groups()
    data = json.load(open(f"{RAW}/toolllama_G123_dfs_train.json"))
    by_group = {"G1": {}, "G2": {}, "G3": {}}
    for ex in data:
        query = ex["conversations"][1]["value"].strip()
        query = query[: -len("Begin!")].strip() if query.endswith("Begin!") else query
        g = groups.get(query, set())
        if len(g) == 1:
            by_group[next(iter(g))].setdefault(query, []).append(ex)
    for k, g in enumerate(("G1", "G2", "G3")):
        queries = sorted(by_group[g])
        random.Random(k).shuffle(queries)
        rows, dropped = [], {"format": 0, "length": 0}
        for q in queries:
            if len(rows) >= n + 256:
                break
            valid = [c for c in map(convert, by_group[g][q]) if c is not None]
            if not valid:
                dropped["format"] += 1
                continue
            messages, tools = random.Random(q).choice(valid)
            length = len(tok.apply_chat_template(messages, tools=tools, tokenize=True, return_dict=False))
            if length > MAX_TOKENS:
                dropped["length"] += 1
                continue
            rows.append({"messages": messages, "tools": tools, "task": g, "query": q, "tokens": length})
        os.makedirs(f"{OUT}/round{k}", exist_ok=True)
        train = []
        for e in range(epochs):
            train += random.Random(100 * k + e).sample(rows[:n], len(rows[:n]))
        for split, part in (("train", train), ("test", rows[n:])):
            with open(f"{OUT}/round{k}/{split}.jsonl", "w") as f:
                for r in part:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
        lengths = sorted(r["tokens"] for r in rows[:n])
        print(f"round{k} {g}: {len(by_group[g])} queries, train {len(rows[:n])}, test {len(rows[n:])}, dropped "
              f"{dropped}, tokens p50 {lengths[len(lengths) // 2]} p90 {lengths[int(0.9 * len(lengths))]}")


if __name__ == "__main__":
    main()

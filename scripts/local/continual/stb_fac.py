"""StableToolBench FAC (final-answer correctness) with the released evaluator (stabletoolbench/Evaluator, a
Llama-3.1-8B-Instruct fine-tune) served by SGLang, in place of toolbench/tooleval/fac_eval.py's vLLM LLM.chat.

Usage: stb_fac.py EVALUATOR_URL CONVERTED_DIR OUT_JSON
CONVERTED_DIR holds <group>.json from convert_to_answer_format.py for the six solvable test groups. As in
fac_eval.py: the prompt is its PROMPT (read from that file), greedy decoding, at most 512 tokens; a query whose
final answer is empty counts as unsolved; the reply is "Solved" iff it contains "solved" and not "unsolved".
The query ids are the solvable ones (solvable_queries/test_query_ids/<group>.json); a query the runner produced no
answer for counts as unsolved. Writes {"groups": {group: solved rate %}, "average": ..., "details": ...}.
"""

import ast
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor

from openai import OpenAI

STB = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../../../third_party/StableToolBench")
GROUPS = ["G1_instruction", "G1_category", "G1_tool", "G2_instruction", "G2_category", "G3_instruction"]


def load_prompt():
    tree = ast.parse(open(f"{STB}/toolbench/tooleval/fac_eval.py").read())
    for node in tree.body:
        if isinstance(node, ast.Assign) and getattr(node.targets[0], "id", None) == "PROMPT":
            return ast.literal_eval(node.value)
    raise RuntimeError("PROMPT not found in fac_eval.py")


def get_response(text):
    text = text.lower().strip()
    return 0 if "unsolved" in text else int("solved" in text)


def main():
    url, converted, out = sys.argv[1].rstrip("/"), sys.argv[2], sys.argv[3]
    prompt = load_prompt()
    client = OpenAI(base_url=f"{url}/v1", api_key="EMPTY")
    model = client.models.list().data[0].id

    def judge(item):
        query, answer = item
        if not answer:
            return 0, "empty final answer"
        if answer.startswith('{\\"'):
            answer = json.loads(answer)["final_answer"]
        reply = client.chat.completions.create(model=model, temperature=0.0, max_tokens=512, messages=[
            {"role": "user", "content": prompt.format(query=query, answer=answer)}]).choices[0].message.content
        return get_response(reply), reply

    result = {"groups": {}, "details": {}}
    for group in GROUPS:
        ids = list(json.load(open(f"{STB}/solvable_queries/test_query_ids/{group}.json")).keys())
        path = f"{converted}/{group}.json"
        data = json.load(open(path)) if os.path.exists(path) else {}
        queries = {q["query_id"]: q["query"] for q in json.load(open(f"{STB}/solvable_queries/test_instruction/{group}.json"))}
        items = [(data[k]["query"], data[k]["answer"]["final_answer"]) if k in data else (queries.get(int(k), ""), "")
                 for k in ids]
        with ThreadPoolExecutor(32) as pool:
            judged = list(pool.map(judge, items))
        result["groups"][group] = round(100 * sum(s for s, _ in judged) / len(ids), 2)
        result["details"][group] = {k: {"solved": s, "evaluation": r} for k, (s, r) in zip(ids, judged)}
        print(group, result["groups"][group], f"({len(data)}/{len(ids)} answered)", flush=True)
    result["average"] = round(sum(result["groups"].values()) / len(GROUPS), 2)
    json.dump(result, open(out, "w"), indent=1, ensure_ascii=False)
    print("average", result["average"])


if __name__ == "__main__":
    main()

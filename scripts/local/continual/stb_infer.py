"""Run StableToolBench's CoT@1 inference (third_party/StableToolBench, toolbench/inference/qa_pipeline_multithread.py)
against a local SGLang server. Run with the StableToolBench Python environment from the StableToolBench root.

Usage: stb_infer.py FORMAT SERVER_URL [qa_pipeline_multithread args...]
  FORMAT chat  OpenAI tool calling (--backbone_model chatgpt_function): the server is started with
               --tool-call-parser qwen25, so the chat template renders the tools and parses <tool_call> blocks.
               The upstream request helper only accepts "gpt*" model names and drops into pdb on any API error;
               it is replaced by one that calls any served model and returns the error (the runner then retries and
               prunes the node, as for an OpenAI failure).
  FORMAT raw   ToolLLaMA's text format (--backbone_model toolllama), for base models: the prompt is rendered by
               raw_sft_rollout.render_toolllama exactly as in training (generation prefix "Assistant:") and sent to
               the server's /generate; generation stops at <|endoftext|>; the reply is parsed with ToolLLaMA's
               react_parser into one tool call. The upstream ToolLLaMA class loads an HF model per process and keeps
               the conversation on the instance; this one is a thread-safe client.
Decoding is greedy for both formats (ToolLLaMA's setting; temperature 0), at most 1024 new tokens.
The unused backbones (ToolLLaMA HF / LoRA / vLLM, Davinci, the retriever) are stubbed so their heavy imports
(vllm, peft, sentence_transformers) are not needed.
"""

import os
import random
import runpy
import string
import sys
import threading
import types

import requests

FORMAT, URL = sys.argv[1], sys.argv[2].rstrip("/")
sys.argv = [sys.argv[0]] + sys.argv[3:]
ROOT = os.getcwd()
sys.path[:0] = [ROOT, f"{ROOT}/toolbench/inference", os.path.dirname(os.path.abspath(__file__))]

for name, attrs in {
    "toolbench.inference.LLM.tool_llama_lora_model": ["ToolLLaMALoRA"],
    "toolbench.inference.LLM.tool_llama_model": ["ToolLLaMA"],
    "toolbench.inference.LLM.tool_llama_vllm_model": ["ToolLLaMA_vllm"],
    "toolbench.inference.LLM.retriever": ["ToolRetriever"],
    "toolbench.inference.LLM.davinci_model": ["Davinci"],
}.items():
    module = types.ModuleType(name)
    for attr in attrs:
        setattr(module, attr, None)
    sys.modules[name] = module

from openai import OpenAI  # noqa: E402

import toolbench.inference.Downstream_tasks.rapidapi_multithread as pipeline  # noqa: E402
import toolbench.inference.LLM.chatgpt_function_model as chatgpt  # noqa: E402

MAX_NEW_TOKENS = 1024


def chat_completion_request(key, base_url, messages, tools=None, tool_choice=None, key_pos=None, model="", stop=None,
                            process_id=0, **args):
    messages = [dict(m) for m in messages if m.get("valid", True) is not False]
    for m in messages:
        m.pop("function_call", None)
    request = {"model": model, "messages": messages, "max_tokens": MAX_NEW_TOKENS, "temperature": 0.0}
    if stop is not None:
        request["stop"] = stop
    if tools:
        request["tools"] = tools
    if tool_choice is not None:
        request["tool_choice"] = tool_choice
    try:
        out = OpenAI(base_url=f"{URL}/v1", api_key="EMPTY").chat.completions.create(**request).model_dump()
        for choice in out["choices"]:  # drop function_call=None, tool_calls=[]: the converter
            choice["message"] = {k: v for k, v in choice["message"].items()
                                 if k == "content" or (v is not None and not (k == "tool_calls" and not v))}
        return out
    except Exception as e:  # e.g. context overflow: the runner prunes this node
        print(f"[process({process_id})] request failed: {e!r}")
        return {"error": str(e), "total_tokens": 0}


class RawToolLLM:
    """Thread-safe stand-in for toolbench's ToolLLaMA, generating through an SGLang server."""

    def __init__(self, model_name_or_path=None, max_sequence_length=None, **_):
        from transformers import AutoTokenizer

        from raw_sft_rollout import render_toolllama

        self.render = render_toolllama
        self.tokenizer = AutoTokenizer.from_pretrained(model_name_or_path)
        self.local = threading.local()

    def change_messages(self, messages):
        self.local.messages = messages

    def add_message(self, message):
        self.local.messages.append(message)

    def display_conversation(self, detailed=False):
        pass

    def parse(self, tools, process_id, **args):
        text = "".join(t for t, _ in self.render(self.local.messages, tools)) + "Assistant:"
        try:
            out = requests.post(f"{URL}/generate", json={"text": text, "sampling_params": {
                "temperature": 0.0, "max_new_tokens": MAX_NEW_TOKENS,
                "stop_token_ids": [self.tokenizer.convert_tokens_to_ids("<|endoftext|>")]}}, timeout=600).json()
            prediction, tokens = out["text"], out["meta_info"]["completion_tokens"]
        except Exception as e:
            print(f"[process({process_id})] generate failed: {e!r}")
            return {"role": "assistant", "content": f"generation error: {e}"}, -1, 0
        thought, action, action_input = pipeline_react_parser(prediction)
        action = action.strip()
        # the runner resolves a tool by function["name"].endswith(action): an empty action (no "Action: " line) or a
        # proper suffix of "Finish" would match the Finish entry and crash (KeyError in api_name_reflect)
        if "Action: " not in prediction or not action or ("Finish".endswith(action) and action != "Finish"):
            action = "invalid_hallucination_function_name"
        call_id = "call_" + "".join(random.choice(string.ascii_letters + string.digits) for _ in range(8))
        message = {"role": "assistant", "content": thought.strip(),
                   "tool_calls": [{"id": call_id, "type": "function",
                                   "function": {"name": action, "arguments": action_input.strip()}}]}
        return message, 0, tokens


def pipeline_react_parser(text):
    """toolbench.inference.utils.react_parser (that module imports torch-only helpers)."""
    thought = text[text.find("Thought: ") + len("Thought: "): text.find("\nAction: ")]
    action = text[text.find("Action: ") + len("Action: "): text.find("\nAction Input: ")]
    action_input = text[text.find("Action Input: ") + len("Action Input: "):]
    return thought, action, action_input


chatgpt.chat_completion_request = chat_completion_request
pipeline.ToolLLaMA = RawToolLLM
if FORMAT not in ("chat", "raw"):
    raise SystemExit("FORMAT must be chat or raw")
runpy.run_path(f"{ROOT}/toolbench/inference/qa_pipeline_multithread.py", run_name="__main__")

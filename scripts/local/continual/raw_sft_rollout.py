"""SFT rollout without a chat template, for base models (--rollout-function-path).

Qwen3-4B-Base never trained its chat tokens: <|im_start|>, <|im_end|>, <tool_call>, ... all keep one small initial
norm (0.357 against a median row norm of 1.16, embeddings tied), so a LoRA / Delta run with frozen embeddings cannot
learn to end an answer with <|im_end|> or to open a call with <tool_call> (TRACE round 0 in the chat template: test
NLL stuck near 9 nats on <|im_end|>, generations never stop). Base models therefore train on raw text that only uses
pretrained tokens, ending every answer with <|endoftext|> (the pretrained document end, row norm 1.22):

- [user, assistant] pairs (TRACE): the format of the TRACE reference code,
      tokens = tok(user) + tok(assistant) + [<|endoftext|>]                 loss on the answer and <|endoftext|>
- tool conversations (ToolBench, rows with "tools"): ToolLLaMA's text format (ToolBench tool-llama-single-round, as
  StableToolBench's ToolLLaMA backbone prompts it), rendered by render_toolllama() below,
      "System: <system + ReAct format + API list>\nUser: <query>\nAssistant:<\nThought: ..\nAction: ..\nAction Input: ..>
       <|endoftext|>\nFunction: <observation>\nAssistant:..."                 loss on every assistant turn and its <|endoftext|>
  stb_infer.py's raw backbone renders the same prompt at test time (generation prefix "Assistant:", stop on
  <|endoftext|>).
Pieces are tokenized separately, as the evaluation tokenizes the prompt alone.
"""

TOKENIZER = None
ROLES = {"system": "System", "user": "User", "tool": "Function", "function": "Function", "assistant": "Assistant"}


def toolllama_system(system, tools):
    """toolbench.utils.process_system_message: ReAct output format and the API list in the system prompt."""
    assert "with a function call to actually excute your step." in system
    system = system.replace(
        "with a function call to actually excute your step.",
        "with a function call to actually excute your step. Your output should follow this format:\n"
        "Thought:\nAction\nAction Input:\n",
    )
    return system + "\nSpecifically, you have access to the following APIs: " + str([t["function"] for t in tools])


def toolllama_assistant(message):
    call = message["tool_calls"][0]["function"]
    return f"\nThought: {message['content']}\nAction: {call['name']}\nAction Input: {call['arguments']}"


def render_toolllama(messages, tools):
    """[(text, trained)] pieces; trained pieces are assistant turns, each followed by <|endoftext|>."""
    pieces = []
    for m in messages:
        role = ROLES[m["role"]]
        if m["role"] == "assistant":
            pieces.append((f"{role}:", False))
            pieces.append((toolllama_assistant(m), True))
            pieces.append(("\n", False))
        else:
            content = toolllama_system(m["content"], tools) if m["role"] == "system" else m["content"]
            pieces.append((f"{role}: {content}\n", False))
    return pieces


def generate_rollout(args, rollout_id, data_buffer, evaluation=False):
    assert not evaluation
    groups = data_buffer.get_samples(args.rollout_batch_size)
    tokenize_samples(args, [sample for (sample,) in groups])
    return groups


def tokenize_samples(args, samples):
    global TOKENIZER
    if TOKENIZER is None:
        from slime.utils.processing_utils import load_tokenizer  # lazy: stb_infer.py imports render_toolllama without slime

        TOKENIZER = load_tokenizer(args.hf_checkpoint, trust_remote_code=True)
    eos = TOKENIZER.convert_tokens_to_ids("<|endoftext|>")

    def ids(text):
        return TOKENIZER(text, add_special_tokens=False)["input_ids"]

    for sample in samples:
        messages, tools = sample.prompt, sample.metadata.get("tools")
        if tools:
            tokens, mask = [], []
            for text, trained in render_toolllama(messages, tools):
                piece = ids(text) + ([eos] if trained else [])
                tokens += piece
                mask += [int(trained)] * len(piece)
        else:
            user, assistant = messages
            assert user["role"] == "user" and assistant["role"] == "assistant", "raw SFT takes [user, assistant] pairs"
            prompt, response = ids(user["content"]), ids(assistant["content"]) + [eos]
            tokens, mask = prompt + response, [0] * len(prompt) + [1] * len(response)
        first = mask.index(1)
        sample.tokens = tokens
        sample.response_length = len(tokens) - first
        sample.loss_mask = mask[first:]
        sample.reward = 0
    return samples

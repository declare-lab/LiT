"""Training-only empirical Fisher diagonal calibration for FISH Mask (--delta-rl-selection fish).

Follows Sung et al. (NeurIPS 2021, "Training Neural Networks with Fixed Sparse Masks"):
for each targeted projection weight matrix, accumulates the per-example squared log-likelihood
gradients sum_{n=1}^{N} (d L_n / d W)^2 in FP32 on CPU, and saves the artifact plus a SHA-256
manifest compatible with --delta-rl-fish-stats.

Supports:
  - SFT / TRACE JSONL with {"messages": [{"role": "user", ...}, {"role": "assistant", ...}]}
    or {"prompt": ..., "answer": ...} (computes cross-entropy on answer tokens only; use --raw
    for base models trained without a chat template).
  - Prompt-only RL JSONL with {"prompt": ...} (computes next-token cross-entropy over the prompt).
  - Qwen2, Qwen3, and hybrid Qwen3.5 (including Gated DeltaNet) models.
"""

import argparse
import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from slime.utils import projection_layout as layout

ROOT = Path(__file__).resolve().parents[2]


def _encode_example(row, tokenizer, *, max_length, raw, no_thinking):
    """Return (input_ids [1, L], labels [1, L]) with -100 on non-target tokens."""
    if "messages" in row:
        messages = row["messages"]
        if len(messages) >= 2 and messages[-1]["role"] == "assistant":
            prompt_msgs, answer_text = messages[:-1], messages[-1]["content"]
            if raw:
                prompt_text = "\n".join(m["content"] for m in prompt_msgs)
                eos = tokenizer.eos_token or ""
                p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
                a_ids = tokenizer.encode(answer_text + eos, add_special_tokens=False)
            else:
                prompt_text = tokenizer.apply_chat_template(
                    prompt_msgs,
                    tokenize=False,
                    add_generation_prompt=True,
                    **({"enable_thinking": False} if no_thinking else {}),
                )
                full_text = tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=False,
                    **({"enable_thinking": False} if no_thinking else {}),
                )
                p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
                full_ids = tokenizer.encode(full_text, add_special_tokens=False)
                a_ids = full_ids[len(p_ids) :]
            ids = (p_ids + a_ids)[:max_length]
            labels = ([-100] * min(len(p_ids), max_length) + a_ids)[:max_length]
            if not any(tok != -100 for tok in labels):
                return None
            return torch.tensor([ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long)

    if "prompt" in row and "answer" in row:
        prompt_text = row["prompt"] if isinstance(row["prompt"], str) else row["prompt"][-1]["content"]
        answer_text = row["answer"]
        eos = tokenizer.eos_token or ""
        p_ids = tokenizer.encode(prompt_text, add_special_tokens=False)
        a_ids = tokenizer.encode(answer_text + eos, add_special_tokens=False)
        ids = (p_ids + a_ids)[:max_length]
        labels = ([-100] * min(len(p_ids), max_length) + a_ids)[:max_length]
        if not any(tok != -100 for tok in labels):
            return None
        return torch.tensor([ids], dtype=torch.long), torch.tensor([labels], dtype=torch.long)

    prompt = row["prompt"]
    if isinstance(prompt, str):
        text = prompt
    else:
        text = tokenizer.apply_chat_template(
            prompt,
            tokenize=False,
            add_generation_prompt=True,
            **({"enable_thinking": False} if no_thinking else {}),
        )
    ids = tokenizer.encode(text, add_special_tokens=False)[:max_length]
    if len(ids) < 2:
        return None
    tensor = torch.tensor([ids], dtype=torch.long)
    return tensor, tensor.clone()


def _canonical_projection_name(name):
    """Map HF module name (e.g. model.language_model.layers.0....) to canonical model.layers.0...."""
    if name.startswith("model.language_model."):
        return "model." + name.removeprefix("model.language_model.")
    return name


def _configure_gradient_checkpointing(model):
    """Enable HF gradient checkpointing while keeping dropout/batchnorm deterministic.

    Transformers only enters its checkpoint branch when ``self.gradient_checkpointing and
    self.training`` is True, and frozen input embeddings require ``enable_input_require_grads``
    (plus non-reentrant checkpointing when supported) so gradients flow into checkpointed layers.
    """
    model.train()
    for module in model.modules():
        if isinstance(module, (torch.nn.modules.dropout._DropoutNd, torch.nn.modules.batchnorm._BatchNorm)):
            module.eval()
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    text_config = getattr(getattr(model, "config", None), "text_config", None)
    if text_config is not None and hasattr(text_config, "use_cache"):
        text_config.use_cache = False
    try:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    except TypeError:
        model.gradient_checkpointing_enable()
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=256)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--dtype", choices=("bf16", "fp32"), default="bf16", help="Storage dtype for Fisher artifact")
    parser.add_argument("--raw", action="store_true", help="Concatenate prompt + answer + EOS without chat template")
    parser.add_argument("--no-thinking", action="store_true", help="Render chat prompts with enable_thinking=False")
    parser.add_argument("--grad-checkpointing", action="store_true", help="Enable gradient checkpointing to save VRAM")
    args = parser.parse_args()

    if args.output.exists():
        raise RuntimeError(f"Calibration artifact already exists: {args.output}")

    torch.manual_seed(42)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
        local_files_only=True,
        trust_remote_code=True,
    ).cuda()

    expected_shapes = layout.projection_shapes(layout.load_text_config(args.model))
    model.requires_grad_(False)
    tracked = {}
    for name, module in model.named_modules():
        canonical = _canonical_projection_name(name)
        if canonical in expected_shapes and hasattr(module, "weight"):
            weight = module.weight
            if tuple(weight.shape) != tuple(expected_shapes[canonical]):
                raise ValueError(
                    f"Shape mismatch at {canonical}: model has {tuple(weight.shape)}, expected {expected_shapes[canonical]}"
                )
            weight.requires_grad_(True)
            tracked[canonical] = weight
    if set(tracked) != set(expected_shapes):
        missing = sorted(set(expected_shapes) - set(tracked))
        raise RuntimeError(f"Missing targeted projections for FISH calibration: {missing[:6]}")

    if args.grad_checkpointing:
        _configure_gradient_checkpointing(model)
    else:
        model.eval()

    # Keep FP32 Fisher diagonal accumulators on CPU so GPU memory stays bounded.
    fisher = {name: torch.zeros(weight.shape, dtype=torch.float32, device="cpu") for name, weight in tracked.items()}
    token_hashes = []
    total_supervised_tokens = 0

    with args.data.open() as stream:
        for line in stream:
            if len(token_hashes) >= args.samples:
                break
            row = json.loads(line)
            encoded = _encode_example(
                row, tokenizer, max_length=args.max_length, raw=args.raw, no_thinking=args.no_thinking
            )
            if encoded is None:
                continue
            input_ids, labels = encoded
            input_ids = input_ids.cuda(non_blocking=True)
            labels = labels.cuda(non_blocking=True)

            model.zero_grad(set_to_none=True)
            outputs = model(input_ids=input_ids, use_cache=False)
            shift_logits = outputs.logits[:, :-1, :].float()
            shift_labels = labels[:, 1:]
            valid = (shift_labels != -100).sum().item()
            if valid == 0:
                continue
            # Mean NLL per example -> empirical Fisher F_i = (1/N) sum_n (d L_n / d theta_i)^2.
            loss = F.cross_entropy(
                shift_logits.reshape(-1, shift_logits.size(-1)),
                shift_labels.reshape(-1),
                ignore_index=-100,
                reduction="mean",
            )
            loss.backward()

            with torch.no_grad():
                for name, weight in tracked.items():
                    if weight.grad is not None:
                        fisher[name].add_(weight.grad.detach().float().square().cpu())

            total_supervised_tokens += int(valid)
            token_hashes.append(hashlib.sha256(input_ids.cpu().numpy().tobytes()).hexdigest())
            if len(token_hashes) % 16 == 0:
                print(f"FISH calibration {len(token_hashes)}/{args.samples}", flush=True)

    if not token_hashes:
        raise RuntimeError("No valid calibration examples found")

    save_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
    inv_n = 1.0 / len(token_hashes)
    payload = {name: (acc * inv_n).to(save_dtype).contiguous() for name, acc in fisher.items()}

    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    save_file(payload, str(temporary))
    temporary.replace(args.output)

    manifest = dict(
        model=str(args.model.resolve()),
        data=str(args.data.resolve()),
        data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        samples=len(token_hashes),
        supervised_tokens=total_supervised_tokens,
        max_length=args.max_length,
        dtype=args.dtype,
        grad_checkpointing=args.grad_checkpointing,
        raw=args.raw,
        enable_thinking=not args.no_thinking,
        seed=42,
        token_hashes=token_hashes,
        statistic="empirical Fisher diagonal: mean of per-example squared NLL gradients",
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
    )
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(
        json.dumps(dict(output=str(args.output), projections=len(payload), samples=len(token_hashes))),
        flush=True,
    )


if __name__ == "__main__":
    main()

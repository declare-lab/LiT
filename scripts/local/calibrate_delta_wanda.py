"""Training-only Qwen3 activation calibration shared by all Wanda learning rates."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from slime.utils.delta_rl_selection import channel_square_sum

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=ROOT / "model/Qwen3-4B")
    parser.add_argument("--data", type=Path, default=ROOT / "data/dapo-math-17k/dapo-math-17k.jsonl")
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--memory-fraction", type=float, default=0.10)
    parser.add_argument("--no-thinking", action="store_true", help="Render prompts with enable_thinking=False")
    args = parser.parse_args()
    if args.output.exists():
        raise RuntimeError("Calibration artifact already exists; do not replace a running experiment input")
    torch.manual_seed(42)
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction)
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            args.model, torch_dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True
        )
        .cuda()
        .eval()
    )
    stats, counts, handles = {}, {}, []
    targets = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")

    def hook_for(name):
        def hook(module, inputs):
            value = channel_square_sum(inputs[0])
            stats[name] = stats[name] + value if name in stats else value
            counts[name] = counts.get(name, 0) + inputs[0].numel() // inputs[0].shape[-1]

        return hook

    for name, module in model.named_modules():
        if name.startswith("model.layers.") and name.split(".")[-1] in targets:
            handles.append(module.register_forward_pre_hook(hook_for(name)))
    selected = []
    with torch.inference_mode(), args.data.open() as stream:
        for index, line in enumerate(stream):
            if index >= args.samples:
                break
            row = json.loads(line)
            text = tokenizer.apply_chat_template(
                row["prompt"],
                tokenize=False,
                add_generation_prompt=True,
                **({"enable_thinking": False} if args.no_thinking else {}),
            )
            tokens = tokenizer(
                text, add_special_tokens=False, truncation=True, max_length=args.max_length, return_tensors="pt"
            ).to("cuda")
            # Decoder only: no vocabulary logits, gradients, rewards or eval data.
            model.model(**tokens, use_cache=False)
            selected.append(hashlib.sha256(tokens.input_ids.cpu().numpy().tobytes()).hexdigest())
            if (index + 1) % 16 == 0:
                print(f"Wanda calibration {index + 1}/{args.samples}", flush=True)
    assert len(selected) == args.samples and len(stats) == model.config.num_hidden_layers * len(targets)
    for handle in handles:
        handle.remove()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix(".tmp")
    save_file({name: value.cpu() for name, value in stats.items()}, str(temporary))
    temporary.replace(args.output)
    manifest = dict(
        model=str(args.model.resolve()),
        data=str(args.data.resolve()),
        data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
        samples=args.samples,
        max_length=args.max_length,
        seed=42,
        source=f"first {args.samples} training prompts of {args.data.name} only",
        enable_thinking=not args.no_thinking,
        token_hashes=selected,
        token_counts=counts,
        statistic="sum of squared input activations",
        sha256=hashlib.sha256(args.output.read_bytes()).hexdigest(),
    )
    args.output.with_suffix(".json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(dict(output=str(args.output), projections=len(stats), samples=len(selected))), flush=True)


if __name__ == "__main__":
    main()

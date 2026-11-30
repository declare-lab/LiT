"""Download and validate the pinned Qwen3.5-9B-Base checkpoint without using GPUs."""
import json
import os
from pathlib import Path

from huggingface_hub import HfApi, snapshot_download
from safetensors import safe_open
from transformers import AutoConfig, AutoTokenizer

from slime.utils import projection_layout as layout

ROOT = Path(__file__).resolve().parents[3]
MODEL = ROOT / "model/Qwen3.5-9B-Base"
STATE = ROOT / "runs/fixedlr-qwen3.5-9b-r16-2e-4-queue"
REPO = "Qwen/Qwen3.5-9B-Base"
REVISION = "68c46c4b3498877f3ef123c856ecfde50c39f404"


def main():
    STATE.mkdir(parents=True, exist_ok=True)
    (STATE / "model.status").write_text("downloading\n")
    snapshot_download(REPO, revision=REVISION, local_dir=MODEL, max_workers=4)
    info = HfApi().model_info(REPO, revision=REVISION, files_metadata=True)
    for entry in info.siblings:
        path = MODEL / entry.rfilename
        assert path.is_file() and path.stat().st_size == entry.size, entry.rfilename
    config = AutoConfig.from_pretrained(MODEL, local_files_only=True)
    text = layout.text_config(config)
    assert (text.num_hidden_layers, text.hidden_size, text.intermediate_size) == (32, 4096, 12288)
    assert (text.num_attention_heads, text.num_key_value_heads, text.head_dim) == (16, 4, 256)
    shapes = layout.projection_shapes(config)
    index = json.loads((MODEL / "model.safetensors.index.json").read_text())["weight_map"]
    actual = {}
    # Read headers only, including all shards; no tensor allocations or CUDA initialization.
    for shard in sorted(set(index.values())):
        with safe_open(MODEL / shard, framework="pt", device="cpu") as reader:
            for key in reader.keys():
                normalized = key.replace("model.language_model.", "model.").removesuffix(".weight")
                if normalized in shapes:
                    actual[normalized] = tuple(reader.get_slice(key).get_shape())
    assert actual == shapes, "Checkpoint projection shapes differ from trainer/rollout layout"
    targeted = sum(o * i for o, i in shapes.values())
    trainable = 16 * sum(o + i for o, i in shapes.values())
    density = 0.006255446726280691
    assert trainable == 43278336 == int(targeted * density)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, local_files_only=True)
    assert tokenizer.convert_tokens_to_ids("<|im_end|>") == 248046
    assert tokenizer.convert_tokens_to_ids("<|endoftext|>") == 248044
    prompt = tokenizer.apply_chat_template(
        [{"role": "user", "content": "Compute 1+1. Put the answer in \\boxed{}."}],
        tokenize=False, add_generation_prompt=True, enable_thinking=False,
    )
    assert prompt and tokenizer.encode(prompt)
    result = dict(repo=REPO, revision=REVISION, projection_count=len(shapes),
                  targeted_weights=targeted, trainable_parameters=trainable, delta_density=density,
                  lora_rank=16, lora_alpha=32, prompt_example=prompt,
                  checked="repository file sizes, safetensors headers, model configuration, tokenizer/template")
    (STATE / "model-validation.json").write_text(json.dumps(result, indent=2) + "\n")
    (STATE / "model.status").write_text("ready\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
    try:
        main()
    except Exception as exc:
        (STATE / "model.status").write_text(f"failed: {type(exc).__name__}: {exc}\n")
        raise

"""CPU preflight: validate LoRA configuration, base assets, and evaluation data."""

import argparse
import hashlib
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

from slime.backends.megatron_utils.lora import add_lora_arguments, lora_metadata, validate_lora_args

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(__doc__)
    add_lora_arguments(parser)
    parser.set_defaults(lora_rank=64)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--num-rollout", type=int, default=1000)
    parser.add_argument("--learning-rate", type=float, default=float(os.getenv("LORA_LR", "1e-5")))
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--train-recompute", choices=["full", "none"], default="full")
    parser.add_argument("--rollout-gpus-per-engine", type=int, choices=[1, 2], default=2)
    args = parser.parse_args()
    args.hf_checkpoint = str(ROOT / "model/Qwen3-4B")
    validate_lora_args(args)
    if not args.lora_rank:
        parser.error("Preflight requires a positive LoRA rank")
    model = Path(args.hf_checkpoint)
    config = json.loads((model / "config.json").read_text())
    index = json.loads((model / "model.safetensors.index.json").read_text())
    for filename in set(index["weight_map"].values()):
        if not (model / filename).is_file():
            raise FileNotFoundError(model / filename)
    manifest = json.loads((ROOT / "data/manifest.json").read_text())
    datasets = {}
    for entry in manifest:
        for filename, expected in entry["jsonl_files"].items():
            content = (ROOT / filename).read_bytes()
            actual = {"rows": len(content.splitlines()), "sha256": hashlib.sha256(content).hexdigest()}
            if actual != expected:
                raise ValueError(f"Dataset differs from downloaded manifest: {filename}")
            datasets[filename] = actual
    h, f = config["hidden_size"], config["intermediate_size"]
    q = config["num_attention_heads"] * config["head_dim"]
    kv = config["num_key_value_heads"] * config["head_dim"]
    dimensions = {
        "q_proj": (h, q),
        "k_proj": (h, kv),
        "v_proj": (h, kv),
        "o_proj": (q, h),
        "gate_proj": (h, f),
        "up_proj": (h, f),
        "down_proj": (f, h),
    }
    count = sum(rank * sum(dimensions[name.rsplit(".", 1)[1]]) for name, rank in args.lora_resolved_ranks.items())
    report = {
        "state": "assets_and_config_validated",
        "utc": datetime.now(timezone.utc).isoformat(),
        "slime_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "lora_source_sha256": hashlib.sha256(
            (ROOT / "slime/backends/megatron_utils/lora.py").read_bytes()
        ).hexdigest(),
        "lora": lora_metadata(args),
        "trainable_parameters": count,
        "adapter_bf16_bytes": count * 2,
        "datasets": datasets,
        "training": {
            "rollouts": args.num_rollout,
            "prompts_per_rollout": 32,
            "samples_per_prompt": 8,
            "temperature": 1.0,
            "lr_initial_candidate": args.learning_rate,
            "weight_decay": args.weight_decay,
            "score_centering": True,
            "bf16_train_and_rollout": True,
            "train_tp_pp_cp": [1, 1, 1],
            "actor_gpus": 8,
            "activation_recompute": args.train_recompute,
            "rollout_gpus_per_engine": args.rollout_gpus_per_engine,
        },
        "evaluation": {"interval": 100, "math500_samples_per_problem": 1, "aime2024_samples_per_problem": 16},
        "long_training_started": False,
    }
    output = args.output or ROOT / f"runs/qwen3-4b-lora-r{args.lora_rank}-sc/preflight.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps(
            {"report": str(output), "trainable_parameters": count, "adapter_bf16_MiB": count * 2 / 2**20},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

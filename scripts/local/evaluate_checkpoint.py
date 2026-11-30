"""Evaluate a pinned step-100 checkpoint or the original HF base, without training."""

import json
import os
from pathlib import Path

import ray

from slime.observability.logging_utils import configure_logger, finish_tracking, init_tracking
from slime.ray.placement_group import create_placement_groups, create_rollout_manager, create_training_models
from slime.utils.arguments import parse_args


def evaluate(args):
    from slime.utils.eval_config import resolve_remove_empty_think

    assert args.num_rollout == 100 and args.skip_eval_before_train
    assert args.no_load_optim and args.no_load_rng
    response_limit = int(os.environ.get("SLIME_EVAL_RESPONSE_LIMIT", "32768"))
    assert response_limit in (3072, 4096, 16384, 32768, 40000)
    selective = bool(os.environ.get("SLIME_EVAL_TRUNCATED_SOURCE"))
    if selective:
        assert response_limit == 40000
        assert args.custom_eval_rollout_log_function_path == "scripts.local.eval_truncated.log_eval"
    assert all(c.max_response_len == response_limit for c in args.eval_datasets)
    out = Path(os.environ["SLIME_RUN_DIR"])
    source = Path(args.load)
    base = os.environ.get("SLIME_EVAL_BASE") == "1"
    if base:
        # An FP8 rollout export of the base is served while Megatron loads the BF16 base it was converted from.
        quantized = "quantization_config" in json.loads((Path(args.hf_checkpoint) / "config.json").read_text())
        assert quantized or source.resolve() == Path(args.hf_checkpoint).resolve()
        assert (source / "config.json").is_file() and any(source.glob("*.safetensors"))
        assert not (source / "latest_checkpointed_iteration.txt").exists()
        # SLIME_EVAL_BASE_LORA=1: the base is served through a fresh LoRA (B = 0, output = base), for models whose
        # full-parameter actor does not fit (as the scale study's 27B base eval).
        assert not getattr(args, "delta_rl_density", 0)
        assert not getattr(args, "lora_rank", 0) or os.environ.get("SLIME_EVAL_BASE_LORA") == "1"
        args.skip_eval_before_train = False  # Record the original model as step 0.
    else:
        assert (source / "latest_checkpointed_iteration.txt").read_text().strip() == "99"
    configure_logger()
    pgs = create_placement_groups(args)
    init_tracking(args)
    manager, _ = create_rollout_manager(args, pgs["rollout"])
    actor, critic = create_training_models(args, pgs, manager)
    # validate_args explicitly sets start_rollout_id=0 for a fresh HF load;
    # create_training_models preserves that value instead of the actor's iteration+1.
    assert critic is None and args.start_rollout_id == (0 if base else 100), args.start_rollout_id
    if args.offload_rollout:
        ray.get(manager.onload_weights.remote())
    actor.update_weights()
    if args.offload_rollout:
        ray.get(manager.onload_kv.remote())
    manifest = dict(
        checkpoint=str((source if base else source / "iter_0000099").resolve()),
        model_kind="base" if base else "trained",
        completed_training_updates=0 if base else 100,
        additional_training_updates=0,
        max_response_len=response_limit,
        evaluation_kind="truncated_resample" if selective else "full",
        delta_rl_eval_layers=os.environ.get("SLIME_DELTA_RL_EVAL_LAYERS") or "all",
        physical_gpu_ids=os.environ["CUDA_VISIBLE_DEVICES"],
        precision="bfloat16",
        datasets=[
            dict(
                name=c.name,
                samples_per_prompt=c.n_samples_per_eval_prompt,
                max_response_len=c.max_response_len,
                temperature=c.temperature,
                top_p=c.top_p,
                top_k=c.top_k,
                remove_empty_think=resolve_remove_empty_think(
                    getattr(c, "remove_empty_think", None), args.hf_checkpoint
                ),
            )
            for c in args.eval_datasets
        ],
    )
    (out / "loaded_checkpoint.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print("EVAL_CHECKPOINT_LOADED " + json.dumps(manifest), flush=True)
    ray.get(manager.eval.remote(0 if base else 99))
    ray.get(manager.dispose.remote())
    finish_tracking(args)


if __name__ == "__main__":
    evaluate(parse_args())

"""Opt-in portable adapter export, without a frozen base or optimizer checkpoint."""
import json
from pathlib import Path


def validate_adapter_only(args):
    if not getattr(args, "save_adapter_only", False):
        return
    lora = bool(getattr(args, "lora_rank", 0))
    delta = bool(getattr(args, "delta_rl_density", 0))
    if lora == delta or getattr(args, "logra_rank", 0):
        raise ValueError("--save-adapter-only requires exactly one of LoRA or Delta")
    if any(getattr(args, key, 1) != 1 for key in (
        "tensor_model_parallel_size", "pipeline_model_parallel_size", "context_parallel_size"
    )):
        raise ValueError("Portable adapter-only checkpoints require TP/PP/CP=1")
    if getattr(args, "async_save", False) or getattr(args, "release_train", False) or getattr(args, "use_critic", False):
        raise ValueError("Adapter-only export cannot serve async/full-training reload or critic checkpoints")
    if not getattr(args, "save", None):
        raise ValueError("--save-adapter-only requires --save")


def save_adapter_only(args, model, iteration):
    import torch.distributed as dist
    from .lora import save_lora_adapter
    from .delta_rl import save_delta_rl_adapter

    validate_adapter_only(args)
    # Refuse silent loss of independently trained base parameters.
    for chunk in model:
        for name, parameter in chunk.named_parameters():
            if parameter.requires_grad and not any(tag in name for tag in (".lora.", ".delta_rl.")):
                raise ValueError(f"Non-adapter trainable parameter would be lost: {name}")
    save_lora_adapter(args, model, iteration)
    save_delta_rl_adapter(args, model, iteration)
    distributed = dist.is_initialized()
    if not distributed or dist.get_rank() == 0:
        root = Path(args.save)
        path = root / f"iter_{iteration:07d}"
        info = {"format": "portable-adapter-only-v1", "iteration": iteration,
                "base_model": str(Path(args.hf_checkpoint).resolve()), "optimizer_saved": False}
        (path / "adapter_checkpoint.json").write_text(json.dumps(info, indent=2) + "\n")
        (root / "adapter_latest_iteration.txt").write_text(str(iteration) + "\n")
    if distributed:
        dist.barrier()

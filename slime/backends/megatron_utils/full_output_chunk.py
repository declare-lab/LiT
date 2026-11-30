"""Opt-in chunked vocabulary projection for full-parameter, TP/CP/PP=1 training."""

from types import MethodType


def inject_full_output_chunk(model, args):
    chunk = getattr(args, "delta_rl_output_chunk_size", 0)
    if not chunk or getattr(args, "delta_rl_density", 0) or getattr(args, "lora_rank", 0):
        return
    if chunk < 1:
        raise ValueError("Output chunk size must be positive")
    for name in ("tensor_model_parallel_size", "context_parallel_size", "pipeline_model_parallel_size"):
        if getattr(args, name, 1) != 1:
            raise ValueError(f"Full output chunking requires {name}=1")
    for name in ("use_megatron_fsdp", "use_custom_fsdp", "mtp_num_layers", "fp8", "logra_rank", "use_critic"):
        if getattr(args, name, None):
            raise ValueError(f"Full output chunking does not support {name}")
    if (
        getattr(args, "rollout_top_p", 1.0) != 1.0
        or getattr(args, "entropy_coef", 0)
        or getattr(args, "use_rollout_entropy", False)
        or not getattr(args, "untie_embeddings_and_output_weights", False)
        or not getattr(args, "accumulate_allreduce_grads_in_fp32", False)
    ):
        raise ValueError("Full output chunking requires top-p 1, diagnostic-only entropy, untied weights and FP32 gradients")
    from .delta_rl import _hidden_output_forward

    output = model.output_layer
    if not hasattr(output, "_forward_impl") or getattr(output, "bias", None) is not None:
        raise ValueError("Full output chunking requires an unbiased Megatron ColumnParallelLinear output")
    output._forward_impl = MethodType(_hidden_output_forward, output)

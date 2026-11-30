"""Coordinate selection (random / magnitude / wanda / fish) and distributed gradient gathering for LiT."""

import zlib

import torch


def distributed_adam(optimizer):
    if optimizer is None:
        return None
    owners = [
        owner
        for owner in getattr(optimizer, "chained_optimizers", [optimizer])
        if hasattr(owner, "model_param_gbuf_map")
    ]
    if len(owners) > 1:
        raise RuntimeError("LiT supports one dense DistributedOptimizer instance")
    return owners[0] if owners else None


def local_parameter_range(owner, parameter):
    if parameter not in owner.model_param_gbuf_map:
        return None
    span = owner._get_model_param_range_map(parameter)["param"]
    return slice(span.start, span.end)


@torch.no_grad()
def gather_selected_gradients(parameters, optimizer):
    """Recover synchronized selected-coordinate gradients from owned ZeRO shards.

    Unowned regions in Megatron's full main_grad buffer are not valid after
    reduce-scatter. Never read those regions as if they were all-reduced.
    """
    owner = distributed_adam(optimizer)
    if owner is None:
        return [getattr(p, "main_grad", p.grad) for p in parameters]
    import torch.distributed as dist

    result = torch.zeros(sum(p.numel() for p in parameters), device=parameters[0].device, dtype=torch.float32)
    offset = 0
    for parameter in parameters:
        span = local_parameter_range(owner, parameter)
        if span is not None:
            result[offset + span.start : offset + span.stop].copy_(parameter.main_grad.view(-1)[span])
        offset += parameter.numel()
    dist.all_reduce(result, group=owner.data_parallel_group)
    return list(result.split([p.numel() for p in parameters]))


@torch.no_grad()
def channel_square_sum(x):
    """Per-input-channel sum of squared activations in FP32 (used by Wanda calibration)."""
    x = x.detach().reshape(-1, x.shape[-1])
    return x.float().square().sum(0)


@torch.no_grad()
def scored_indices(n_out, n_in, count, score_chunk, *, device, exclude=None, chunk_size=1 << 20):
    """Streaming exact top-K positive FP32 scores, ties by smaller coordinate.

    O(chunk + K) temporary storage; never materializes a dense score/mask.
    Returns indices sorted by descending score and their scores.
    """
    size = n_out * n_in
    if not 0 < count <= size < 2**31:
        raise ValueError("Selection requires 0 < K <= N < 2**31")
    excluded = exclude.long().sort().values if exclude is not None else None
    best = torch.empty(0, device=device, dtype=torch.int64)
    mask = (1 << 31) - 1
    for start in range(0, size, chunk_size):
        ids = torch.arange(start, min(size, start + chunk_size), device=device)
        scores = score_chunk(ids).float().contiguous()
        if not torch.isfinite(scores).all() or (scores < 0).any():
            raise ValueError("Selection scores must be finite and nonnegative")
        keys = scores.view(torch.int32).long() * (1 << 31) + mask - ids
        if excluded is not None and excluded.numel():
            positions = torch.searchsorted(excluded, ids).clamp_max(excluded.numel() - 1)
            keys.masked_fill_(excluded[positions] == ids, -1)
        best = torch.cat((best, keys.topk(min(count, keys.numel()), sorted=False).values))
        best = best.topk(min(count, best.numel()), sorted=False).values
    best = best.sort(descending=True).values
    best = best[best >= 0]
    return (mask - (best & mask)).int(), (best >> 31).int().view(torch.float32)


def random_indices(size, count, seed, name, *, device):
    """Uniform K-of-N coordinates per projection, sorted; reproducible from (seed, projection name)."""
    if not 0 < count <= size < 2**31:
        raise ValueError("Selection requires 0 < K <= N < 2**31")
    # The CPU generator (mt19937) keeps only the low 32 bits of its seed, so the run seed must be mixed into
    # them (seed 0 keeps the crc32-only support).
    mixed = zlib.crc32(name.encode()) ^ ((seed * 0x9E3779B9) & 0xFFFFFFFF)
    generator = torch.Generator(device="cpu").manual_seed(mixed)
    return torch.randperm(size, generator=generator)[:count].sort().values.to(device=device, dtype=torch.int32)


@torch.no_grad()
def magnitude_indices(weight, count, chunk_size=1 << 20):
    """Exact top-K by |W|, ties broken by smaller flat index; returns sorted int32 coordinates."""
    if weight.dtype not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError("Magnitude selection requires BF16/FP16/FP32 weights")
    flat = weight.detach().reshape(-1)
    indices, _ = scored_indices(
        *weight.shape, count, lambda ids: flat[ids].float().abs(), device=weight.device, chunk_size=chunk_size
    )
    return indices.sort().values


@torch.no_grad()
def wanda_indices(weight, count, col_square_sum):
    """Exact top-K by |W_rc| * ||X_c||_2 (Wanda); returns sorted int32 coordinates."""
    norms = col_square_sum.to(device=weight.device, dtype=torch.float32).sqrt()
    if norms.shape != (weight.shape[1],) or not (norms > 0).any():
        raise ValueError("Missing/invalid Wanda calibration activations")
    flat = weight.detach().reshape(-1)
    indices, _ = scored_indices(
        *weight.shape, count, lambda ids: flat[ids].float().abs() * norms[ids % weight.shape[1]], device=weight.device
    )
    return indices.sort().values


@torch.no_grad()
def fish_indices(fisher_diag, count, *, expected_shape=None, device=None, chunk_size=1 << 20):
    """Exact top-K by empirical Fisher information diagonal (FISH Mask); returns sorted int32 coordinates."""
    if expected_shape is not None and tuple(fisher_diag.shape) != tuple(expected_shape):
        raise ValueError(f"FISH calibration shape mismatch: expected {tuple(expected_shape)}, got {tuple(fisher_diag.shape)}")
    if fisher_diag.ndim != 2:
        raise ValueError(f"FISH calibration tensor must be 2-D, got shape {tuple(fisher_diag.shape)}")
    target_device = fisher_diag.device if device is None else device
    scores_2d = fisher_diag.detach().to(device=target_device)
    flat = scores_2d.reshape(-1)
    if not (flat > 0).any():
        raise ValueError("Missing/invalid FISH calibration scores (all zero)")
    indices, _ = scored_indices(
        *scores_2d.shape, count, lambda ids: flat[ids].float(), device=target_device, chunk_size=chunk_size
    )
    return indices.sort().values

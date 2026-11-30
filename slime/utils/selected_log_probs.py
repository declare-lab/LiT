"""One full-vocabulary normalization for sampled and SC tokens, TP=1.

The entropy output is a diagnostic (no gradient). Duplicate selected ids are
supported: their gradients must add, including sampled tokens in the SC head.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _stats(Z, P, V: tl.constexpr, S: tl.constexpr, TEMP: tl.constexpr, NT: tl.constexpr, BLOCK: tl.constexpr):
    # int64 rows: row * stride exceeds int32 once N * V > 2**31 (~14k tokens at V=151936).
    row, tile = tl.program_id(0).to(tl.int64), tl.program_id(1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    z = tl.load(Z + row * S + col, col < V, other=-float("inf")).to(tl.float32) / TEMP
    m = tl.max(z, 0)
    e = tl.exp(z - m)
    s = tl.sum(e, 0)
    weighted = tl.sum(e * tl.where(col < V, z - m, 0.0), 0)
    ptr = (row * NT + tile) * 3
    tl.store(P + ptr, m)
    tl.store(P + ptr + 1, s)
    tl.store(P + ptr + 2, weighted)


@triton.jit
def _finish(
    Z,
    IDS,
    P,
    OUT,
    ENT,
    NORM,
    V: tl.constexpr,
    S: tl.constexpr,
    K: tl.constexpr,
    TEMP: tl.constexpr,
    NT: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    tiles = tl.arange(0, BT)
    ptr = (row * NT + tiles) * 3
    m = tl.load(P + ptr, tiles < NT, other=-float("inf"))
    s = tl.load(P + ptr + 1, tiles < NT, other=0.0)
    w = tl.load(P + ptr + 2, tiles < NT, other=0.0)
    maximum = tl.max(m, 0)
    delta = tl.where(tiles < NT, m - maximum, 0.0)
    scale = tl.exp(delta)
    denominator = tl.sum(s * scale, 0)
    log_denom = tl.log(denominator)
    # H = log(sum exp(z-M)) - E[z-M], stable for large common offsets.
    entropy = log_denom - tl.sum((w + s * delta) * scale, 0) / denominator
    tl.store(ENT + row, entropy)
    tl.store(NORM + row * 2, maximum)
    tl.store(NORM + row * 2 + 1, 1.0 / denominator)
    k = tl.arange(0, BK)
    ids = tl.load(IDS + row * K + k, k < K, other=-1)
    valid = (k < K) & (ids >= 0) & (ids < V)
    z = tl.load(Z + row * S + ids, valid, other=0.0).to(tl.float32) / TEMP
    tl.store(OUT + row * K + k, tl.where(valid, (z - maximum) - log_denom, 0.0), k < K)


@triton.jit
def _dense_backward(
    Z,
    IDS,
    GRAD,
    NORM,
    DZ,
    V: tl.constexpr,
    S: tl.constexpr,
    K: tl.constexpr,
    TEMP: tl.constexpr,
    BLOCK: tl.constexpr,
    BK: tl.constexpr,
):
    # int64 rows: row * stride exceeds int32 once N * V > 2**31 (~14k tokens at V=151936).
    row, tile = tl.program_id(0).to(tl.int64), tl.program_id(1)
    k = tl.arange(0, BK)
    ids = tl.load(IDS + row * K + k, k < K, other=-1)
    g = tl.load(GRAD + row * K + k, (k < K) & (ids >= 0) & (ids < V), other=0.0)
    total = tl.sum(g, 0)
    m = tl.load(NORM + row * 2)
    inv = tl.load(NORM + row * 2 + 1)
    col = tile * BLOCK + tl.arange(0, BLOCK)
    z = tl.load(Z + row * S + col, col < V, other=0.0).to(tl.float32) / TEMP
    dz = -tl.exp(z - m) * inv * total / TEMP
    tl.store(DZ + row * V + col, dz, col < V)


@triton.jit
def _sparse_backward(IDS, GRAD, DZ, V: tl.constexpr, K: tl.constexpr, TEMP: tl.constexpr, BK: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    k = tl.arange(0, BK)
    ids = tl.load(IDS + row * K + k, k < K, other=-1)
    valid = (k < K) & (ids >= 0) & (ids < V)
    g = tl.load(GRAD + row * K + k, valid, other=0.0) / TEMP
    tl.atomic_add(DZ + row * V + ids, g, valid, sem="relaxed")


def _forward_cuda(logits, ids, temperature):
    n, v = logits.shape
    k = ids.shape[1]
    # FP32 gradients avoid rounding each sparse accumulation in BF16.
    if logits.dtype != torch.float32:
        raise ValueError("Fused selected logprobs requires FP32 logits")
    block = 4096
    nt = triton.cdiv(v, block)
    partial = torch.empty((n, nt, 3), device=logits.device, dtype=torch.float32)
    out = torch.empty((n, k), device=logits.device, dtype=torch.float32)
    entropy = torch.empty(n, device=logits.device, dtype=torch.float32)
    norm = torch.empty((n, 2), device=logits.device, dtype=torch.float32)
    if n:
        _stats[(n, nt)](logits, partial, v, logits.stride(0), temperature, nt, block)
        _finish[(n,)](
            logits,
            ids,
            partial,
            out,
            entropy,
            norm,
            v,
            logits.stride(0),
            k,
            temperature,
            nt,
            triton.next_power_of_2(nt),
            triton.next_power_of_2(k),
        )
    return out, entropy, norm


def _backward_cuda(logits, ids, grad, norm, temperature):
    n, v = logits.shape
    k = ids.shape[1]
    dz = torch.empty(logits.shape, device=logits.device, dtype=torch.float32)
    if n:
        _dense_backward[(n, triton.cdiv(v, 4096))](
            logits,
            ids,
            grad,
            norm,
            dz,
            v,
            logits.stride(0),
            k,
            temperature,
            4096,
            triton.next_power_of_2(k),
        )
        _sparse_backward[(n,)](ids, grad, dz, v, k, temperature, triton.next_power_of_2(k))
    return dz


class _SelectedLogProbs(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits, ids, temperature):
        n, v = logits.shape
        k = ids.shape[1]
        ids = ids.contiguous()
        ctx.temperature = temperature
        if logits.is_cuda:
            out, entropy, norm = _forward_cuda(logits, ids, temperature)
            ctx.save_for_backward(logits, ids, norm)
        else:
            logp = (logits.float() / temperature).log_softmax(-1)
            valid = (ids >= 0) & (ids < v)
            out = logp.gather(-1, ids.clamp(0, v - 1)).masked_fill(~valid, 0.0)
            entropy = -(logp.exp() * logp).sum(-1)
            ctx.save_for_backward(logits, ids, logp.exp())
        ctx.mark_non_differentiable(entropy)
        return out, entropy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad, grad_entropy):
        logits, ids, norm = ctx.saved_tensors
        n, v = logits.shape
        k = ids.shape[1]
        grad = grad.contiguous()
        if logits.is_cuda:
            dz = _backward_cuda(logits, ids, grad, norm, ctx.temperature)
        else:
            grad = grad.masked_fill((ids < 0) | (ids >= v), 0.0)
            dz = -norm * grad.sum(-1, keepdim=True)
            dz.scatter_add_(-1, ids.clamp(0, v - 1), grad)
            dz.div_(ctx.temperature)
        return dz.to(logits.dtype), None, None


def selected_log_probs(logits, ids, temperature=1.0):
    if logits.ndim != 2 or ids.ndim != 2 or ids.shape[0] != logits.shape[0]:
        raise ValueError("Expected logits [N,V] and ids [N,K]")
    if logits.stride(-1) != 1 or ids.shape[1] < 1 or temperature <= 0:
        raise ValueError("Expected contiguous vocabulary, positive K and temperature")
    return _SelectedLogProbs.apply(logits, ids, temperature)


def _chunk_logits(hidden, weight):
    # Same arithmetic as the output layer followed by Float16Module's cast: GEMM in the weight dtype, then FP32.
    return torch.nn.functional.linear(hidden.to(weight.dtype), weight).float()


class _SelectedLogProbsFromHidden(torch.autograd.Function):
    """selected_log_probs(hidden @ weight^T) without materializing [N, V]: logits exist one chunk of rows at a
    time and are recomputed in backward. Trainable weights accumulate wgrad in FP32, including directly
    into Megatron's main_grad buffer when present."""

    @staticmethod
    def forward(ctx, hidden, weight, ids, temperature, chunk):
        n, k = hidden.shape[0], ids.shape[1]
        ids = ids.contiguous()
        out = torch.empty((n, k), device=hidden.device, dtype=torch.float32)
        entropy = torch.empty(n, device=hidden.device, dtype=torch.float32)
        norm = torch.empty((n, 2), device=hidden.device, dtype=torch.float32)
        for start in range(0, n, chunk):
            rows = slice(start, min(n, start + chunk))
            out[rows], entropy[rows], norm[rows] = _forward_cuda(
                _chunk_logits(hidden[rows], weight), ids[rows], temperature
            )
        ctx.temperature, ctx.chunk = temperature, chunk
        # Keep the actual Parameter for Megatron's DDP hook flag. Saved tensor unpacking can return a view.
        ctx.weight_parameter = weight if weight.requires_grad else None
        ctx.main_grad = getattr(weight, "main_grad", None) if weight.requires_grad else None
        ctx.save_for_backward(hidden, weight, ids, norm)
        ctx.mark_non_differentiable(entropy)
        return out, entropy

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, grad, grad_entropy):
        hidden, weight, ids, norm = ctx.saved_tensors
        grad = grad.contiguous()
        dh = torch.empty_like(hidden)
        dw = None
        if ctx.needs_input_grad[1]:
            import fused_weight_gradient_mlp_cuda

            dw = ctx.main_grad
            if dw is None:
                dw = torch.zeros_like(weight, dtype=torch.float32)
            elif dw.dtype != torch.float32 or not hasattr(ctx.weight_parameter, "grad_added_to_main_grad"):
                raise ValueError("Chunked output requires FP32 main_grad and Megatron DDP gradient hooks")
        for start in range(0, hidden.shape[0], ctx.chunk):
            rows = slice(start, min(hidden.shape[0], start + ctx.chunk))
            dz = _backward_cuda(
                _chunk_logits(hidden[rows], weight), ids[rows], grad[rows], norm[rows], ctx.temperature
            )
            # The unchunked path rounds dlogits to the weight dtype (Float16Module cast) before the dgrad GEMM.
            dz_low = dz.to(weight.dtype)
            dh[rows] = (dz_low @ weight).to(hidden.dtype)
            if dw is not None:
                # Same fused FP32 accumulation as the native Megatron output layer; do not round each
                # chunk's weight gradient to BF16 or retain a full [N,V] gradient.
                fused_weight_gradient_mlp_cuda.wgrad_gemm_accum_fp32(
                    hidden[rows].to(weight.dtype).contiguous(), dz_low.contiguous(), dw
                )
            del dz, dz_low
        if dw is not None:
            if ctx.main_grad is not None:
                # Match Megatron's native fused-wgrad contract: trigger its DDP hook, which skips adding
                # this dummy gradient because main_grad already contains the accumulated result.
                parameter = ctx.weight_parameter
                parameter.grad_added_to_main_grad = True
                dw = torch.zeros_like(weight) if getattr(parameter, "zero_out_wgrad", False) else torch.empty_like(weight)
            else:
                dw = dw.to(weight.dtype)
        return dh, dw, None, None, None


def selected_log_probs_from_hidden(hidden, weight, ids, temperature=1.0, chunk=1024):
    if hidden.ndim != 2 or weight.ndim != 2 or ids.ndim != 2 or ids.shape[0] != hidden.shape[0]:
        raise ValueError("Expected hidden [N,H], weight [V,H] and ids [N,K]")
    if not hidden.is_cuda or ids.shape[1] < 1 or temperature <= 0 or chunk < 1:
        raise ValueError("Expected CUDA tensors, positive K, temperature and chunk")
    return _SelectedLogProbsFromHidden.apply(hidden, weight, ids, temperature, chunk)

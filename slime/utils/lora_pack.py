"""Fused assembly / gradient extraction for uniform-rank QKV or gate/up LoRA.

Preserves canonical independent parameters and the existing packed GEMMs.
General and mixed-rank configurations retain their original implementation.
"""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(
    A0,
    B0,
    A1,
    B1,
    A2,
    B2,
    A,
    B,
    IN_FEATURES: tl.constexpr,
    R: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    G: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    ai = j % (R * IN_FEATURES)
    branch = j // (R * IN_FEATURES)
    av0 = tl.load(A0 + ai, (j < C * R * IN_FEATURES) & (branch == 0), other=0.0)
    av1 = tl.load(A1 + ai, (j < C * R * IN_FEATURES) & (branch == 1), other=0.0)
    av2 = tl.load(A2 + ai, (j < C * R * IN_FEATURES) & (branch == 2), other=0.0)
    tl.store(A + j, av0 + av1 + av2, j < C * R * IN_FEATURES)
    width = W0 + W1 + W2
    row = j // (C * R)
    col = j % (C * R)
    group = row // width
    local = row % width
    valid = row < G * width
    p0 = (group * W0 + local) * R + col
    p1 = (group * W1 + local - W0) * R + col - R
    p2 = (group * W2 + local - W0 - W1) * R + col - 2 * R
    v0 = tl.load(B0 + p0, valid & (local < W0) & (col < R), other=0.0)
    v1 = tl.load(B1 + p1, valid & (local >= W0) & (local < W0 + W1) & (col >= R) & (col < 2 * R), other=0.0)
    v2 = tl.load(B2 + p2, valid & (local >= W0 + W1) & (col >= 2 * R), other=0.0)
    tl.store(B + j, v0 + v1 + v2, valid)


@triton.jit
def _unpack(
    DA,
    DB,
    A0,
    B0,
    A1,
    B1,
    A2,
    B2,
    IN_FEATURES: tl.constexpr,
    R: tl.constexpr,
    W0: tl.constexpr,
    W1: tl.constexpr,
    W2: tl.constexpr,
    G: tl.constexpr,
    C: tl.constexpr,
    BLOCK: tl.constexpr,
):
    j = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    width = W0 + W1 + W2
    for branch in tl.static_range(C):
        if branch == 0:
            ap, bp, w, offset = A0, B0, W0, 0
        elif branch == 1:
            ap, bp, w, offset = A1, B1, W1, W0
        else:
            ap, bp, w, offset = A2, B2, W2, W0 + W1
        a = tl.load(DA + branch * R * IN_FEATURES + j, j < R * IN_FEATURES, other=0.0)
        tl.store(ap + j, a, j < R * IN_FEATURES)
        row, col = j // R, j % R
        packed_row = (row // w) * width + offset + row % w
        b = tl.load(DB + packed_row * C * R + branch * R + col, j < G * w * R, other=0.0)
        tl.store(bp + j, b, j < G * w * R)


class _Pack(torch.autograd.Function):
    @staticmethod
    def forward(ctx, groups, *params):
        count = len(params) // 2
        rank, ni = params[0].shape
        widths = [p.shape[0] // groups for p in params[1::2]]
        padded = params if count == 3 else (*params, params[0], params[1])
        sizes = widths + [0] * (3 - count)
        a = params[0].new_empty((rank * count, ni))
        b = params[0].new_empty((sum(widths) * groups, rank * count))
        _pack[(triton.cdiv(max(a.numel(), b.numel()), 1024),)](*padded, a, b, ni, rank, *sizes, groups, count, 1024)
        ctx.meta = groups, count, rank, ni, sizes
        return a, b

    @staticmethod
    @torch.autograd.function.once_differentiable
    def backward(ctx, da, db):
        groups, count, rank, ni, sizes = ctx.meta
        da, db = da.contiguous(), db.contiguous()
        grads = []
        for width in sizes[:count]:
            grads.extend([da.new_empty((rank, ni)), db.new_empty((groups * width, rank))])
        padded = grads if count == 3 else [*grads, grads[0], grads[1]]
        _unpack[(triton.cdiv(max(g.numel() for g in grads), 1024),)](
            da, db, *padded, ni, rank, *sizes, groups, count, 1024
        )
        return None, *grads


def pack_lora(groups, *params):
    return _Pack.apply(groups, *params)

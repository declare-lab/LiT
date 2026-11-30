"""Triton kernels for LiT (fixed-coordinate sparse updates): SDDMM, feature-major copy, and CSR add."""

import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None
    tl = None


def _require_triton_cuda(*tensors: torch.Tensor) -> None:
    if triton is None:
        raise RuntimeError("the element-sparse backend requires triton")
    if any(not tensor.is_cuda for tensor in tensors):
        raise RuntimeError("the element-sparse backend requires CUDA tensors")


if triton is not None:

    @triton.jit
    def _sddmm_grad_values_kernel(
        input_ptr,
        grad_output_ptr,
        linear_indices_ptr,
        grad_values_ptr,
        n_tokens,
        in_features,
        input_stride_token,
        input_stride_feature,
        grad_output_stride_token,
        grad_output_stride_feature,
        n_values: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        """Compute only the K selected dW entries by token reduction."""
        value_offsets = tl.program_id(0) * BLOCK_K + tl.arange(0, BLOCK_K)
        value_mask = value_offsets < n_values
        linear = tl.load(linear_indices_ptr + value_offsets, mask=value_mask, other=0).to(tl.int64)
        rows = linear // in_features
        columns = linear - rows * in_features
        accumulator = tl.zeros((BLOCK_K,), dtype=tl.float32)

        for token_start in tl.range(0, n_tokens, BLOCK_T):
            token_offsets = (token_start + tl.arange(0, BLOCK_T)).to(tl.int64)
            token_mask = token_offsets < n_tokens
            selected_input = tl.load(
                input_ptr
                + token_offsets[None, :] * input_stride_token
                + columns[:, None] * input_stride_feature,
                mask=value_mask[:, None] & token_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            selected_grad_output = tl.load(
                grad_output_ptr
                + token_offsets[None, :] * grad_output_stride_token
                + rows[:, None] * grad_output_stride_feature,
                mask=value_mask[:, None] & token_mask[None, :],
                other=0.0,
            ).to(tl.float32)
            accumulator += tl.sum(selected_input * selected_grad_output, axis=1)

        tl.store(grad_values_ptr + value_offsets, accumulator, mask=value_mask)

    @triton.jit
    def _feature_major_copy_kernel(X, Y, T, F, S0, S1):
        rows = (tl.program_id(0) * 32 + tl.arange(0, 32)).to(tl.int64)
        cols = (tl.program_id(1) * 32 + tl.arange(0, 32)).to(tl.int64)
        mask = (rows[:, None] < T) & (cols[None, :] < F)
        values = tl.load(X + rows[:, None] * S0 + cols[None, :] * S1, mask, 0)
        tl.store(Y + cols[None, :] * T + rows[:, None], values, mask)

    @triton.jit
    def _csr_add_fp32_kernel(X, V, COL, RP, OUT, T, NO, XS0, XS1, OS0, OS1, G: tl.constexpr, BT: tl.constexpr):
        rows = tl.program_id(0) * G + tl.arange(0, G)
        tokens = tl.program_id(1) * BT + tl.arange(0, BT)
        row_ok = rows < NO
        mask = row_ok[:, None] & (tokens[None, :] < T)
        begin = tl.load(RP + rows, row_ok, 0)
        end = tl.load(RP + rows + 1, row_ok, 0)
        count = tl.max(end - begin, 0)
        acc = tl.zeros((G, BT), dtype=tl.float32)
        # Each output row sums its own nonzeros in CSR order; rows are vectorized, never reassociated.
        for offset in range(count):
            pos = begin + offset
            active = pos < end
            col = tl.load(COL + pos, active, 0).to(tl.int64)
            value = tl.load(V + pos, active, 0.0).to(tl.float32)
            x = tl.load(X + tokens[None, :].to(tl.int64) * XS0 + col[:, None] * XS1, mask & active[:, None], 0.0)
            acc += value[:, None] * x.to(tl.float32)
        out_ptr = OUT + tokens[None, :].to(tl.int64) * OS0 + rows[:, None] * OS1
        base = tl.load(out_ptr, mask, 0.0).to(tl.float32)
        tl.store(out_ptr, (base + acc).to(OUT.dtype.element_ty), mask)


def _launch_sddmm_grad_values(
    input_2d: torch.Tensor,
    grad_output: torch.Tensor,
    linear_indices: torch.Tensor,
    grad_values: torch.Tensor,
    *,
    in_features: int,
    block_k: int,
    block_t: int,
) -> None:
    _require_triton_cuda(input_2d, grad_output, linear_indices, grad_values)
    grid = (triton.cdiv(grad_values.numel(), block_k),)
    _sddmm_grad_values_kernel[grid](
        input_2d,
        grad_output,
        linear_indices,
        grad_values,
        input_2d.shape[0],
        in_features,
        input_2d.stride(0),
        input_2d.stride(1),
        grad_output.stride(0),
        grad_output.stride(1),
        n_values=grad_values.numel(),
        BLOCK_K=block_k,
        BLOCK_T=block_t,
        num_warps=4,
        enable_fp_fusion=False,
    )


def feature_major_copy(source: torch.Tensor) -> torch.Tensor:
    """Bitwise tiled layout copy, avoiding TensorIterator's strided stores."""
    if source.t().is_contiguous():
        return source
    _require_triton_cuda(source)
    target = torch.empty((source.shape[1], source.shape[0]), device=source.device, dtype=source.dtype)
    _feature_major_copy_kernel[(triton.cdiv(source.shape[0], 32), triton.cdiv(source.shape[1], 32))](
        source,
        target,
        source.shape[0],
        source.shape[1],
        source.stride(0),
        source.stride(1),
        num_warps=4,
    )
    return target.t()


def csr_add_fp32_(out, x, values, cols, row_ptr):
    """out[t, r] = round(out[t, r] + sum_j values[r, j] * x[t, col_j]), FP32 accumulator, one rounding.

    Shared by the trainer (unmerged adapter) and the SGLang plugin, so both add bit-identical deltas for the same
    x and base output. The token block size only tiles the grid; it does not change any element's summation.
    """
    _require_triton_cuda(out, x, values, cols, row_ptr)
    x2, out2 = x.reshape(-1, x.shape[-1]), out.reshape(-1, out.shape[-1])
    tokens, rows = out2.shape
    if tokens == 0:
        return out
    block_t = 16 if tokens <= 64 else 64
    grid = (triton.cdiv(rows, 8), triton.cdiv(tokens, block_t))
    _csr_add_fp32_kernel[grid](
        x2, values, cols, row_ptr, out2, tokens, rows, *x2.stride(), *out2.stride(), G=8, BT=block_t, num_warps=4
    )
    return out

"""Fixed-coordinate additive updates without materializing dense weight gradients."""

import torch
from torch.autograd.function import once_differentiable


def grouped_metadata(indices, n_out, n_in):
    """CSR order is implicit. CSC order and pointers use O(K+in+out) storage."""
    rows = indices.long() // n_in
    cols = indices.long() % n_in
    order = (cols * n_out + rows).argsort(stable=True).to(torch.int32)
    row_ptr = torch.cat((indices.new_zeros(1), rows.bincount(minlength=n_out).cumsum(0).int()))
    col_ptr = torch.cat((indices.new_zeros(1), cols.bincount(minlength=n_in).cumsum(0).int()))
    return row_ptr, order, col_ptr


# dense-gather: rows of dY^T X computed per chunk (FP32 output) before gathering; 256 MiB per chunk.
_DENSE_GATHER_CHUNK_ELEMENTS = 1 << 26
_DENSE_GATHER_MAX_CACHE = 512
_dense_gather_bounds = {}


def _dense_gather_chunks(indices, n_out, n_in):
    """(row0, row1, k0, k1) per row chunk; sorted flat indices make each chunk a contiguous slice."""
    rows = max(1, _DENSE_GATHER_CHUNK_ELEMENTS // n_in)
    key = (indices.data_ptr(), indices.numel(), indices._version, n_out, n_in)
    chunks = _dense_gather_bounds.get(key)
    if chunks is None:
        starts = torch.arange(0, n_out + rows, rows, device=indices.device).clamp_(max=n_out)
        bounds = torch.searchsorted(indices.long(), starts * n_in).tolist()
        if len(_dense_gather_bounds) >= _DENSE_GATHER_MAX_CACHE:
            _dense_gather_bounds.clear()
        chunks = [
            (r0, min(r0 + rows, n_out), k0, k1)
            for r0, k0, k1 in zip(range(0, n_out, rows), bounds, bounds[1:], strict=False)
            if k1 > k0
        ]
        _dense_gather_bounds[key] = chunks
    return chunks


def dense_gather_grad_values(x, dy, indices, out):
    """out[k] = sum_t dy[t, row_k] * x[t, col_k] from chunked dense dY^T X with FP32 accumulation and output.

    Same arithmetic as the SDDMM kernel (BF16 products, FP32 sums, one rounding to out.dtype) at
    tensor-core GEMM speed; random coordinates touch every tile, so no block can be skipped.
    """
    n_in = x.shape[-1]
    flat, dyt = indices.long(), dy.t()
    for r0, r1, k0, k1 in _dense_gather_chunks(indices, dy.shape[-1], n_in):
        block = torch.mm(dyt[r0:r1], x, out_dtype=torch.float32)
        out[k0:k1] = block.view(-1)[flat[k0:k1] - r0 * n_in].to(out.dtype)
    return out


class _SelectedWeightGrad(torch.autograd.Function):
    """Identity on the merged-weight GEMM output; backward adds dv = sum_t x[t, col] * dy[t, row].

    dX already comes from the frozen GEMM with the merged weight, so no sparse dX term exists.
    """

    @staticmethod
    def forward(ctx, base_output, x, values, indices, backend, grad_enabled):
        x2 = x.reshape(-1, x.shape[-1])
        if backend == "compact-h2" and grad_enabled:
            # The no-grad first pass of activation recompute never reaches backward; skip its copy.
            # (Grad mode is always off inside Function.forward, so the caller passes it in.)
            from .delta_rl_kernels import feature_major_copy

            x2 = feature_major_copy(x2)
        ctx.save_for_backward(x2, indices)
        ctx.backend, ctx.value_dtype = backend, values.dtype
        return base_output.view_as(base_output)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        x, indices = ctx.saved_tensors
        dy = grad_output.reshape(-1, grad_output.shape[-1])
        dv = torch.empty(indices.numel(), device=dy.device, dtype=ctx.value_dtype)
        if ctx.backend == "compact-h2":
            from .delta_rl_kernels import _launch_sddmm_grad_values, feature_major_copy

            _launch_sddmm_grad_values(
                x, feature_major_copy(dy), indices, dv, in_features=x.shape[-1], block_k=16, block_t=128
            )
        elif ctx.backend == "dense-gather":
            dense_gather_grad_values(x, dy, indices, dv)
        else:
            rows, cols = indices.long() // x.shape[-1], indices.long() % x.shape[-1]
            acc = torch.float64 if x.dtype == torch.float64 else torch.float32
            for start in range(0, dv.numel(), 256):
                end = start + 256
                dv[start:end] = (x[:, cols[start:end]].to(acc) * dy[:, rows[start:end]].to(acc)).sum(0).to(dv.dtype)
        return grad_output, None, dv, None, None, None


def selected_weight_grad(base_output, x, values, indices, backend):
    return _SelectedWeightGrad.apply(base_output, x, values, indices, backend, torch.is_grad_enabled())


class _SparseDeltaAddFP32(torch.autograd.Function):
    """Unmerged adapter branch: y = round(base + sum_j v_j x[:, col_j]) per row, FP32 accumulation, no dense dW.

    Uses the kernel the SGLang plugin runs, so rollout and training add bit-identical deltas for the same x and
    base output. dX adds the transposed branch over CSC order; dv is the selected-coordinate token reduction.
    """

    @staticmethod
    def forward(ctx, base_output, x, values, indices, row_ptr, cols, csc_order, col_ptr, csc_rows, grad_enabled):
        from .delta_rl_kernels import csr_add_fp32_, feature_major_copy

        x2 = x.reshape(-1, x.shape[-1])
        if grad_enabled:
            x2 = feature_major_copy(x2)
        output = base_output.reshape(-1, base_output.shape[-1]).clone()
        csr_add_fp32_(output, x2, values, cols, row_ptr)
        ctx.save_for_backward(x2, values, indices, csc_order, col_ptr, csc_rows)
        ctx.input_shape = x.shape
        return output.reshape(base_output.shape)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        from .delta_rl_kernels import _launch_sddmm_grad_values, csr_add_fp32_, feature_major_copy

        x, values, indices, csc_order, col_ptr, csc_rows = ctx.saved_tensors
        dy = feature_major_copy(grad_output.reshape(-1, grad_output.shape[-1]))
        dx = dv = None
        if ctx.needs_input_grad[1]:
            dx = torch.zeros(x.shape, device=x.device, dtype=grad_output.dtype)
            csr_add_fp32_(dx, dy, values[csc_order.long()], csc_rows, col_ptr)
            dx = dx.reshape(ctx.input_shape)
        if ctx.needs_input_grad[2]:
            dv = torch.empty_like(values)
            _launch_sddmm_grad_values(x, dy, indices, dv, in_features=x.shape[-1], block_k=16, block_t=128)
        return grad_output, dx, dv, None, None, None, None, None, None, None


def sparse_delta_add_fp32(base_output, x, values, indices, row_ptr, cols, csc_order, col_ptr, csc_rows):
    return _SparseDeltaAddFP32.apply(
        base_output, x, values, indices, row_ptr, cols, csc_order, col_ptr, csc_rows, torch.is_grad_enabled()
    )

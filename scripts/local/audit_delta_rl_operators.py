"""Bounded kernel audit using actual Qwen3-4B checkpoint support; not training throughput."""

import argparse
import json
from pathlib import Path

import torch
from safetensors import safe_open

from slime.utils.delta_rl import grouped_metadata
from slime.utils.delta_rl_kernels import _launch_sddmm_grad_values as sddmm
from slime.utils.delta_rl_kernels import _launch_stable_bf16_contiguous_grouped_add as csr
from slime.utils.delta_rl_kernels import _launch_stable_bf16_grouped_add as csc


def time_ms(fn, repeats=5):
    for _ in range(3):
        fn()
    torch.cuda.synchronize()
    starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeats)]
    for start, end in zip(starts, ends, strict=True):
        start.record()
        fn()
        end.record()
    torch.cuda.synchronize()
    return sorted(start.elapsed_time(end) for start, end in zip(starts, ends, strict=True))[repeats // 2]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument(
        "--checkpoint", default="runs/delta-rl-validation/smoke/checkpoints/iter_0000002/delta_rl.safetensors"
    )
    parser.add_argument("--output", type=Path, default=Path("runs/delta-rl-operator-audit"))
    parser.add_argument("--tokens", nargs="+", type=int, default=[512, 2048, 8192])
    opt = parser.parse_args()
    opt.output.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(20261007)
    rows = []
    shapes = [
        ("self_attention.linear_qkv", 2560, 6144),
        ("self_attention.linear_proj", 4096, 2560),
        ("mlp.linear_fc1", 2560, 19456),
        ("mlp.linear_fc2", 9728, 2560),
    ]
    with safe_open(opt.checkpoint, framework="pt", device="cuda") as checkpoint:
        for kind, n_in, n_out in shapes:
            prefix = "module.module.decoder.layers.0." + kind + ".delta_rl."
            indices, values = (checkpoint.get_tensor(prefix + key) for key in ("linear_indices", "values"))
            rp, order, cp = grouped_metadata(indices, n_out, n_in)
            for tokens in opt.tokens:
                x = torch.randn(tokens, n_in, device="cuda", dtype=torch.bfloat16)
                base = torch.randn(tokens, n_out, device="cuda", dtype=torch.bfloat16)
                dy = torch.randn_like(base)
                dv = torch.empty_like(values)

                def old_forward():
                    out = base.clone()
                    csr(x, values, indices, rp, out, in_features=n_in, block_t=32)
                    return out

                def new_forward():
                    out = torch.empty_like(base)
                    xt = x.t().contiguous().t()
                    csr(xt, values, indices, rp, out, in_features=n_in, block_t=32, initial=base, num_warps=1)
                    return out

                def old_dx():
                    dx = torch.zeros_like(x)
                    csc(dy, values, indices, order, cp, dx, in_features=n_in, reverse=True, block_t=32)
                    return dx

                def new_dx():
                    dx = torch.empty_like(xt)
                    dyt = dy.t().contiguous().t()
                    csc(
                        dyt,
                        values,
                        indices,
                        order,
                        cp,
                        dx,
                        in_features=n_in,
                        reverse=True,
                        block_t=32,
                        zero_initial=True,
                        num_warps=1,
                    )
                    return dx

                def grad_values():
                    sddmm(x, dy, indices, dv, in_features=n_in, block_k=16, block_t=128)

                # These transposes are shared with CSR forward / CSC backward in autograd.
                xt, dyt = x.t().contiguous().t(), dy.t().contiguous().t()

                def new_grad_values():
                    sddmm(xt, dyt, indices, dv, in_features=n_in, block_k=16, block_t=128)

                torch.testing.assert_close(old_forward(), new_forward(), rtol=0, atol=0)
                torch.testing.assert_close(old_dx(), new_dx(), rtol=0, atol=0)
                grad_values()
                before_dv = dv.clone()
                new_grad_values()
                dv_layout_mismatches = int((dv != before_dv).sum())
                dv_max_ulp = int((dv.view(torch.int16).int() - before_dv.view(torch.int16).int()).abs().max())
                torch.testing.assert_close(dv, before_dv, rtol=0.01, atol=0.02)
                # Independent FP64 selected-coordinate oracle sampled across full support.
                selected = torch.linspace(0, len(values) - 1, 257, device="cuda").long()
                # Include every layout-sensitive coordinate, especially near-zero
                # cancellation where an ULP-only metric is misleading.
                selected = torch.unique(torch.cat((selected, (dv != before_dv).nonzero().flatten())))
                coords = indices[selected].long()
                expected = (x[:, coords % n_in].double() * dy[:, coords // n_in].double()).sum(0).bfloat16()
                torch.testing.assert_close(dv[selected], expected, rtol=0.01, atol=0.02)
                abs_error = (dv[selected].float() - expected.float()).abs()
                near_zero = expected.abs() < 1
                near_zero_error = float(abs_error[near_zero].max()) if near_zero.any() else 0.0
                funcs = dict(
                    before_csr=old_forward,
                    after_csr=new_forward,
                    before_csc=old_dx,
                    after_csc=new_dx,
                    before_sddmm=grad_values,
                    after_sddmm=new_grad_values,
                )
                row = dict(
                    projection=kind,
                    tokens=tokens,
                    n_in=n_in,
                    n_out=n_out,
                    selected=len(values),
                    exact_fusion_equivalence=True,
                    sddmm_layout_mismatches=dv_layout_mismatches,
                    sddmm_max_bf16_ulp=dv_max_ulp,
                    sddmm_oracle_checked=len(selected),
                    sddmm_oracle_max_abs=float(abs_error.max()),
                    sddmm_oracle_near_zero_max_abs=near_zero_error,
                    milliseconds={name: time_ms(fn) for name, fn in funcs.items()},
                )
                rows.append(row)
                print(json.dumps(row), flush=True)
                if tokens == 2048:
                    with torch.profiler.profile(
                        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
                    ) as prof:
                        for name, fn in funcs.items():
                            with torch.profiler.record_function(name):
                                fn()
                        torch.cuda.synchronize()
                    prof.export_chrome_trace(str(opt.output / (kind + ".trace.json")))
                    (opt.output / (kind + ".txt")).write_text(
                        prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=30)
                    )
                (opt.output / "kernels.json").write_text(
                    json.dumps(
                        dict(
                            gpu=torch.cuda.get_device_name(),
                            checkpoint=opt.checkpoint,
                            scope="single projection, real support, synthetic BF16 activations; not end-to-end MFU",
                            results=rows,
                        ),
                        indent=2,
                    )
                    + "\n"
                )


if __name__ == "__main__":
    main()

"""A/B of Delta-RL merged backward (dv for the selected coordinates): compact-h2 vs dense-gather.

Fixed inputs with the Qwen3-4B fused projection shapes, density 0.009 random coordinates, one
microbatch of T tokens. Times forward+backward of selected_weight_grad only (the frozen GEMM and
dX are identical for both backends) and compares dv against an FP64 reference on a coordinate
sample. Usage: CUDA_VISIBLE_DEVICES=0 python scripts/local/benchmark_delta_dv_backends.py [--tokens 18432]
"""

import argparse
import json

import torch

from slime.utils.delta_rl import selected_weight_grad

SHAPES = {"qkv": (6144, 2560), "o": (2560, 4096), "gate_up": (19456, 2560), "down": (2560, 9728)}


def run(backend, x, dy, indices, n_out):
    values = torch.zeros(indices.numel(), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    base = torch.zeros(x.shape[0], n_out, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    out = selected_weight_grad(base, x, values, indices, backend)
    out.backward(dy)
    return values.grad


def bench(backend, x, dy, indices, n_out, repeats):
    for _ in range(3):
        run(backend, x, dy, indices, n_out)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    times = []
    for _ in range(repeats):
        start.record()
        run(backend, x, dy, indices, n_out)
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return sorted(times)[len(times) // 2]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=18432)
    parser.add_argument("--density", type=float, default=0.009)
    parser.add_argument("--repeats", type=int, default=20)
    args = parser.parse_args()
    torch.manual_seed(0)
    report = {}
    for name, (n_out, n_in) in SHAPES.items():
        x = torch.randn(args.tokens, n_in, device="cuda", dtype=torch.bfloat16)
        dy = torch.randn(args.tokens, n_out, device="cuda", dtype=torch.bfloat16) * 1e-3
        count = int(args.density * n_out * n_in)
        indices = torch.randperm(n_out * n_in, device="cuda")[:count].sort().values.int()
        grads = {b: run(b, x, dy, indices, n_out).float() for b in ("compact-h2", "dense-gather")}
        sample = torch.randperm(count, device="cuda")[:4096]
        rows, cols = indices[sample].long() // n_in, indices[sample].long() % n_in
        exact = (dy.double()[:, rows] * x.double()[:, cols]).sum(0)
        scale = exact.abs().max().item()
        row = {"count": count}
        for b, g in grads.items():
            row[f"{b}_ms"] = round(bench(b, x, dy, indices, n_out, args.repeats), 3)
            row[f"{b}_max_rel_err_vs_fp64"] = (g[sample].double() - exact).abs().max().item() / scale
        row["max_abs_diff_between_backends_over_bf16_ulp"] = (
            grads["compact-h2"] - grads["dense-gather"]
        ).abs().max().item() / (scale * 2**-8)
        report[name] = row
        print(name, json.dumps(row), flush=True)
    total = {b: sum(r[f"{b}_ms"] for r in report.values()) for b in ("compact-h2", "dense-gather")}
    print("per-layer total ms", json.dumps(total), "speedup", round(total["compact-h2"] / total["dense-gather"], 2))


if __name__ == "__main__":
    main()

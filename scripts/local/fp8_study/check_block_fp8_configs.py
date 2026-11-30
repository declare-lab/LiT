# Check the tuned block-FP8 configs for this GPU: output equals the default config's output, and re-time both (alone).
import glob
import json
import os
import sys

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, f"{ROOT}/third_party/sglang/benchmark/kernels/quantization")
import tuning_block_wise_kernel as tbk  # noqa: E402

DEFAULT = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 32, "num_warps": 4, "num_stages": 3}
dev = torch.cuda.get_device_name().replace(" ", "_")
for path in sorted(glob.glob(f"{ROOT}/third_party/sglang/python/sglang/srt/layers/quantization/configs/N=*device_name={dev},*")):
    name = os.path.basename(path)
    N, K = (int(x.split("=")[1]) for x in name.split(",")[:2])
    for M, cfg in sorted(json.load(open(path)).items(), key=lambda x: int(x[0])):
        M = int(M)
        g = torch.Generator(device="cuda").manual_seed(0)
        A = (torch.randn(M, K, device="cuda", generator=g) * 50).to(torch.float8_e4m3fn)
        B = (torch.randn(N, K, device="cuda", generator=g) * 50).to(torch.float8_e4m3fn)
        As = torch.rand(M, (K + 127) // 128, device="cuda", generator=g) * 1e-2
        Bs = torch.rand((N + 127) // 128, (K + 127) // 128, device="cuda", generator=g) * 1e-2
        ref = tbk.w8a8_block_matmul(A, B, As, Bs, [128, 128], DEFAULT, torch.bfloat16).float()
        out = tbk.w8a8_block_matmul(A, B, As, Bs, [128, 128], cfg, torch.bfloat16).float()
        err = ((out - ref).abs().max() / ref.abs().max()).item()
        t_d = tbk.benchmark_config(A, B, As, Bs, [128, 128], DEFAULT, torch.bfloat16, num_iters=50)
        t_t = tbk.benchmark_config(A, B, As, Bs, [128, 128], cfg, torch.bfloat16, num_iters=50)
        print(f"N={N} K={K} M={M}: rel_err {err:.1e}  default {t_d:.2f} tuned {t_t:.2f} ({t_d / t_t:.2f}x)", flush=True)

# Tune SGLang's triton W8A8 block-FP8 GEMM (block 128x128) for the four Qwen3-4B linear shapes on the local GPU and
# write configs/N=..,K=..,device_name=<gpu>,dtype=fp8_w8a8,block_shape=[128, 128].json into SGLang's config dir
# (SGLang otherwise falls back to one default config on GPUs without tuned files, e.g. RTX 4090).
# M grid = decode CUDA-graph batch sizes (1..32) plus 48, 64 (BLOCK_M <= 64); decode dominates rollout time.
# Usage: tune_block_fp8_qwen3_4b.py   (run from the slime root with the slime venv)
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, f"{ROOT}/third_party/sglang/benchmark/kernels/quantization")
import tuning_block_wise_kernel as tbk  # noqa: E402

SHAPES = [(6144, 2560), (2560, 4096), (19456, 2560), (2560, 9728)]  # qkv, o, gate_up, down
if os.environ.get("TUNE_SHAPES"):  # e.g. TUNE_SHAPES=2 to tune one shape per process (triton compiles are serial)
    SHAPES = [SHAPES[int(i)] for i in os.environ["TUNE_SHAPES"].split(",")]
MS = [1, 2, 4, 8, 12, 16, 24, 32, 48, 64]  # larger M (prefill chunks) falls back to the nearest key, 64
SAVE = f"{ROOT}/third_party/sglang/python/sglang/srt/layers/quantization/configs"
DEFAULT = {"BLOCK_SIZE_M": 64, "BLOCK_SIZE_N": 128, "BLOCK_SIZE_K": 128, "GROUP_SIZE_M": 32, "num_warps": 4, "num_stages": 3}
space = [c for c in tbk.get_configs_compute_bound() if 128 % c["BLOCK_SIZE_K"] == 0]
torch.cuda.set_device(0)
t0 = time.time()


def bench(M, N, K, config):
    A = torch.randn(M, K, device="cuda").clamp(-400, 400).to(torch.float8_e4m3fn)
    B = torch.randn(N, K, device="cuda").clamp(-400, 400).to(torch.float8_e4m3fn)
    As = torch.rand(M, (K + 127) // 128, device="cuda") * 1e-2
    Bs = torch.rand((N + 127) // 128, (K + 127) // 128, device="cuda") * 1e-2
    return tbk.benchmark_config(A, B, As, Bs, [128, 128], config, torch.bfloat16, num_iters=20)


for N, K in SHAPES:
    best = {}
    for M in MS:
        cand = [c for c in space if c["BLOCK_SIZE_M"] <= 64]
        times = []
        for c in cand:
            try:
                times.append((bench(M, N, K, c), c))
            except Exception:  # invalid config (out of shared memory etc.)
                pass
        t_best, c_best = min(times, key=lambda x: x[0])
        t_def = bench(M, N, K, DEFAULT)
        best[M] = c_best
        print(f"[{time.time() - t0:6.0f}s] N={N} K={K} M={M}: default {t_def:.1f} -> tuned {t_best:.1f} "
              f"({t_def / t_best:.2f}x) {c_best}", flush=True)
    tbk.save_configs(N, K, 128, 128, best, SAVE, "fp8", None)
print("TUNE_DONE", flush=True)

#!/usr/bin/env bash
# Single 24 GB GPU (RTX 4090) LiT GRPO run on Qwen3-4B-Base:
# FP8-stored base with W8A16 compute (--delta-rl-fp8-base, PRECISION=bf16), 0.05% density (~1.82M params),
# fixed lr=2e-4 (no KL step control), 8,192 max rollout length, chunked output log-probs, and trainer offload.
# Decode CUDA graphs are captured up to bs 32 (= max running requests); SGLang caps them at 24 on a 24 GB card otherwise.
# Training microbatch = 8192 response + 2048 prompt tokens.
S="$(cd "$(dirname "$0")" && pwd)"
GPU=${1:-0}
EXTRA_KL="--delta-rl-fp8-base --delta-rl-output-chunk-size 1024 --offload-train --sglang-max-running-requests 32 --sglang-chunked-prefill-size 512 --sglang-max-prefill-tokens 512 --sglang-schedule-conservativeness 1.5 --sglang-max-total-tokens 90000 --sglang-cuda-graph-max-bs-decode 32" \
  bash "$S/fp8_run_nowait.sh" "$GPU" 2 qwen3-4b-base-fp8-delta-adapter-d0.0005-lr2e-4-w8a16-1gpu-r8k-p512-b256-t1.0 delta \
  LR=2e-4 DENSITY=0.0005 DELTA_EXECUTION=adapter NUM_GPUS=1 SGLANG_MEM_FRACTION=0.75 \
  TRAIN_RESPONSE_LEN=8192 MAX_TOKENS_PER_GPU=10240 SLIME_DEBUG_UNTRACKED_MEM=1 NCCL_MAX_NCHANNELS=1 PRECISION=bf16

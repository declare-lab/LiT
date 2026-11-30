#!/usr/bin/env bash
# Single-GPU memory-minimal Delta FP8 run, 8k training responses (usage: fp8_1gpu_8k.sh [GPU]).
# FP8 base + chunked output log-probs + trainer offload during rollout + capped SGLang concurrency/prefill.
# Training microbatch = 8192 response + 2048 prompt tokens (was 16384 + 2048).
S="$(cd "$(dirname "$0")" && pwd)"
GPU=${1:-4}
KL="--delta-rl-kl-control realized --delta-rl-kl-budget 3e-4 --delta-rl-kl-budget-final 3e-5 --delta-rl-kl-budget-steps 300 --delta-rl-kl-alpha-max 100 --delta-rl-fp8-base"
EXTRA_KL="$KL --delta-rl-output-chunk-size 1024 --offload-train --sglang-max-running-requests 32 --sglang-chunked-prefill-size 2048 --sglang-max-prefill-tokens 2048 --sglang-schedule-conservativeness 1.5" \
  bash $S/fp8_run.sh $GPU 2 qwen3-4b-base-fp8-delta-adapter-d0.0005-klcross-b3e-4-fp8base-1gpu-r8k-b256-t1.0 delta \
  DENSITY=0.0005 DELTA_EXECUTION=adapter NUM_GPUS=1 SGLANG_MEM_FRACTION=0.12 \
  TRAIN_RESPONSE_LEN=8192 MAX_TOKENS_PER_GPU=10240 SLIME_DEBUG_UNTRACKED_MEM=1 NCCL_MAX_NCHANNELS=1

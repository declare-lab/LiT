#!/usr/bin/env bash
# 30-step single-GPU Delta FP8 (all layers, LOW_MEM, 8k) saving per-step selected-coordinate gradients
# (SLIME_DEBUG_DELTA_GRADS=1) for analyze_delta_grads.py (usage: gradlog_30step.sh [GPU]).
S="$(cd "$(dirname "$0")" && pwd)"
KL="--delta-rl-kl-control realized --delta-rl-kl-budget 3e-4 --delta-rl-kl-budget-final 3e-5 --delta-rl-kl-budget-steps 300 --delta-rl-kl-alpha-max 100"
EXTRA_KL="$KL" bash $S/fp8_run.sh ${1:-5} 3 qwen3-4b-base-fp8-delta-adapter-d0.0005-klcross-b3e-4-1gpu-r8k-gradlog-30step delta \
  DENSITY=0.0005 DELTA_EXECUTION=adapter NUM_GPUS=1 LOW_MEM=1 TRAIN_RESPONSE_LEN=8192 NUM_ROLLOUT=30 SLIME_DEBUG_DELTA_GRADS=1

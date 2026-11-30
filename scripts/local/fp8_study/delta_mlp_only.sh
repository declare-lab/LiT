#!/usr/bin/env bash
# MLP-only Delta FP8 + FP8 base, 4 GPUs (usage: delta_mlp_only.sh [GPUS]); queues until GPUS are free.
S="$(cd "$(dirname "$0")" && pwd)"
KL="--delta-rl-kl-control realized --delta-rl-kl-budget 3e-4 --delta-rl-kl-budget-final 3e-5 --delta-rl-kl-budget-steps 300 --delta-rl-kl-alpha-max 100 --delta-rl-fp8-base --delta-rl-target-modules gate_proj up_proj down_proj"
EXTRA_KL="$KL" bash $S/fp8_run.sh ${1:-0,1,2,3} 0 qwen3-4b-base-fp8-delta-adapter-mlp-d0.0005-klcross-b3e-4-fp8base-b256-t1.0 delta \
  DENSITY=0.0005 DELTA_EXECUTION=adapter

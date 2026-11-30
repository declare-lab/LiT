#!/usr/bin/env bash
# Delta FP8 + FP8 base with the delta only in LAYERS (all 7 projections, density 0.05% of those layers), 4 GPUs.
# Usage: delta_layers.sh LAYERS [GPUS] [LANE]   e.g. delta_layers.sh 10-23 0,1,2,3 0; queues until GPUS are free.
S="$(cd "$(dirname "$0")" && pwd)"
LAYERS=$1
KL="--delta-rl-kl-control realized --delta-rl-kl-budget 3e-4 --delta-rl-kl-budget-final 3e-5 --delta-rl-kl-budget-steps 300 --delta-rl-kl-alpha-max 100 --delta-rl-fp8-base --delta-rl-layers $LAYERS"
EXTRA_KL="$KL" bash $S/fp8_run.sh ${2:-0,1,2,3} ${3:-0} qwen3-4b-base-fp8-delta-adapter-d0.0005-L${LAYERS//,/_}-klcross-b3e-4-fp8base-b256-t1.0 delta \
  DENSITY=0.0005 DELTA_EXECUTION=adapter

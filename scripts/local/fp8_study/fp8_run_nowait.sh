#!/usr/bin/env bash
# Usage: fp8_run.sh GPUS LANE NAME MODE [KEY=VALUE ...]   (extra env assignments are passed to the run script)
# Same as fp8_run.sh but starts immediately (the GPU may hold a memory blocker).
# 32 prompts x 8, T=1.0, 100 steps, eval/save at 100.
set -uo pipefail
GPUS=$1; LANE=$2; NAME=$3; MODE=$4; shift 4
cd "$(dirname "$0")/../../.."
mkdir -p runs/$NAME
env MODE=$MODE LR=1e-4 PRECISION=fp8 MODEL_DIR=$PWD/model/Qwen3-4B-Base HF_CHECKPOINT=$PWD/model/Qwen3-4B-Base-FP8 \
  ROLLOUT_BATCH_SIZE=32 ROLLOUT_TEMPERATURE=1.0 NUM_ROLLOUT=100 EVAL_INTERVAL=100 SAVE_INTERVAL=100 \
  ROLLOUT_GPUS_PER_ENGINE=1 NUM_GPUS=4 CUDA_VISIBLE_DEVICES=$GPUS RAY_ADDRESS=local RAY_TMPDIR=/tmp/fp8$LANE \
  SLIME_SGLANG_PORT_BASE=$((15000 + LANE * 500)) SLIME_TRAIN_PORT_BASE=$((20000 + LANE * 500)) \
  RUN_NAME=$NAME EXTRA_ARGS="--rollout-stop-token-ids 151645 ${EXTRA_KL:-}" "$@" \
  bash scripts/local/run_qwen3_4b_default.sh > runs/$NAME/train-$(date +%Y%m%dT%H%M%S).log 2>&1

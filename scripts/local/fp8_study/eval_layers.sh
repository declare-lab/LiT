#!/usr/bin/env bash
# Usage: eval_layers.sh GPU LANE LAYERS [CKPT_RUN]   (LAYERS: "all", "5-25", "0-4,26-35")
# MATH-500 (16k) of a trained Delta FP8 adapter checkpoint with the delta kept only in LAYERS.
set -euo pipefail
GPU=$1; LANE=$2; LAYERS=$3; RUN=${4:-qwen3-4b-base-fp8-delta-adapter-d0.0005-klcross-b3e-4-b256-t1.0}
S="$(cd "$(dirname "$0")" && pwd)"
cd "$S/../../.."
OUT=$PWD/runs/eval-layers-${RUN#qwen3-4b-base-}-L${LAYERS//,/_}
mkdir -p $OUT
[[ $LAYERS == all ]] && LAYERS=""
KL="--delta-rl-kl-control realized --delta-rl-kl-budget 3e-4 --delta-rl-kl-budget-final 3e-5 --delta-rl-kl-budget-steps 300 --delta-rl-kl-alpha-max 100"
env MODE=delta DENSITY=0.0005 DELTA_EXECUTION=adapter LR=1e-4 PRECISION=fp8 \
  MODEL_DIR=$PWD/model/Qwen3-4B-Base HF_CHECKPOINT=$PWD/model/Qwen3-4B-Base-FP8 \
  ROLLOUT_BATCH_SIZE=32 ROLLOUT_TEMPERATURE=1.0 NUM_ROLLOUT=100 ROLLOUT_GPUS_PER_ENGINE=1 NUM_GPUS=1 \
  CUDA_VISIBLE_DEVICES=$GPU RAY_ADDRESS=local RAY_TMPDIR=/tmp/evl$LANE WANDB_MODE=disabled \
  SLIME_SGLANG_PORT_BASE=$((15000 + LANE * 500)) SLIME_TRAIN_PORT_BASE=$((20000 + LANE * 500)) \
  SLIME_RUN_DIR=$OUT SLIME_EVAL_RESPONSE_LIMIT=16384 SLIME_DELTA_RL_EVAL_LAYERS="$LAYERS" \
  EVAL_CONFIG=$S/eval_math500_16k.yaml EXTRA_ARGS="--rollout-stop-token-ids 151645 $KL" \
  bash -c 'exec(){ shift 2; command exec python -m scripts.local.evaluate_checkpoint "$@"; }; source scripts/local/run_qwen3_4b_default.sh "$@"' \
  scripts/local/run_qwen3_4b_default.sh --load $PWD/runs/$RUN/checkpoints --no-load-optim --no-load-rng \
  > $OUT/eval-$(date +%Y%m%dT%H%M%S).log 2>&1

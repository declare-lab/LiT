#!/usr/bin/env bash
# MMLU (scripts/local/eval_mmlu.yaml) of one finished run's step-100 checkpoint, or of a base model, on one GPU.
# Usage: eval_mmlu.sh GPU LANE RUN   (RUN = a runs/ directory name, or base-bf16 / base-fp8)
# Writes runs/eval-mmlu-<RUN>/. The run's model-construction flags are rebuilt from its name below.
set -euo pipefail
GPU=$1; LANE=$2; RUN=$3
S="$(cd "$(dirname "$0")" && pwd)"
cd "$S/../../.."
ROOT=$PWD
BASE=$ROOT/model/Qwen3-4B-Base; FP8=$ROOT/model/Qwen3-4B-Base-FP8
OUT=$ROOT/runs/eval-mmlu-$RUN
CFG=(MODEL_DIR=$BASE HF_CHECKPOINT=$BASE PRECISION=bf16); EXTRA=""; LOAD=$ROOT/runs/$RUN/checkpoints; EVAL_BASE=0
case "$RUN" in
  base-bf16) CFG+=(MODE=full); LOAD=$BASE; EVAL_BASE=1 ;;
  base-fp8) CFG+=(MODE=full PRECISION=fp8 HF_CHECKPOINT=$FP8); LOAD=$BASE; EVAL_BASE=1 ;;
  *-full-*) CFG+=(MODE=full); [[ $RUN == *fp8* ]] && CFG+=(PRECISION=fp8 HF_CHECKPOINT=$FP8) ;;
  *-logra-r*) r=${RUN#*-logra-r}; CFG+=(MODE=logra LOGRA_RANK=${r%%-*} KL_CONTROL=fd) ;;
  *-lora-r16-merged-*) CFG+=(MODE=lora LORA_ROLLOUT=merged) ;;
  *fp8-lora-r16-w8a16-1gpu*) CFG+=(MODE=lora LOW_MEM=1 NUM_GPUS=1 HF_CHECKPOINT=$FP8 TRAIN_RESPONSE_LEN=8192) ;;
  *bf16-lora-r16-1gpu*) CFG+=(MODE=lora) ;;
  *-delta-random-merged-*)
    d=0.009; [[ $RUN =~ -d(0\.[0-9]+) ]] && d=${BASH_REMATCH[1]}
    CFG+=(MODE=delta DENSITY=$d DELTA_EXECUTION=merged) ;;
  *fp8-delta-adapter*w8a16-1gpu*) CFG+=(MODE=delta DENSITY=0.0005 DELTA_EXECUTION=adapter LOW_MEM=1 NUM_GPUS=1 HF_CHECKPOINT=$FP8 TRAIN_RESPONSE_LEN=8192) ;;
  *fp8-delta-adapter*)
    CFG+=(MODE=delta DENSITY=0.0005 DELTA_EXECUTION=adapter PRECISION=fp8 HF_CHECKPOINT=$FP8)
    [[ $RUN == *fp8base* ]] && EXTRA+=" --delta-rl-fp8-base"
    [[ $RUN == *-mlp-* ]] && EXTRA+=" --delta-rl-target-modules gate_proj up_proj down_proj"
    if [[ $RUN =~ -L([0-9_-]+)-klcross ]]; then EXTRA+=" --delta-rl-layers ${BASH_REMATCH[1]//_/,}"; fi ;;
  *) echo "eval_mmlu.sh: no model configuration for $RUN" >&2; exit 2 ;;
esac
mkdir -p $OUT
env "${CFG[@]}" ROLLOUT_BATCH_SIZE=32 ROLLOUT_TEMPERATURE=1.0 NUM_ROLLOUT=100 ROLLOUT_GPUS_PER_ENGINE=1 NUM_GPUS=1 \
  CUDA_VISIBLE_DEVICES=$GPU RAY_ADDRESS=local RAY_TMPDIR=/tmp/mmlu$LANE WANDB_MODE=disabled \
  SLIME_SGLANG_PORT_BASE=$((15000 + LANE * 500)) SLIME_TRAIN_PORT_BASE=$((24000 + LANE * 500)) \
  SLIME_RUN_DIR=$OUT SLIME_EVAL_RESPONSE_LIMIT=4096 SLIME_EVAL_BASE=$([[ $EVAL_BASE == 1 ]] && echo 1 || echo 0) \
  EVAL_CONFIG=$ROOT/scripts/local/eval_mmlu.yaml EXTRA_ARGS="--rollout-stop-token-ids 151645$EXTRA" \
  bash -c 'exec(){ shift 2; command exec python -m scripts.local.evaluate_checkpoint "$@"; }; source scripts/local/run_qwen3_4b_default.sh "$@"' \
  scripts/local/run_qwen3_4b_default.sh --load $LOAD --no-load-optim --no-load-rng \
  > $OUT/eval-$(date +%Y%m%dT%H%M%S).log 2>&1

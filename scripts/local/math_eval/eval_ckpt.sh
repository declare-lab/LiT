#!/usr/bin/env bash
# Four extra math sets (AMC23 x16, Minerva, OlympiadBench, College MATH; scripts/local/math_eval/eval_{16k,3k}.yaml)
# on one finished run's step-100 checkpoint, or on a base model.
# Usage: eval_ckpt.sh GPUS LANE RUN
#   RUN = a runs/ directory name (scale study or 4-GPU / 1-GPU study), or base-qwen3-4b / base-qwen3-4b-fp8 / base-qwen3-8b /
#         base-qwen2.5-math-7b / base-qwen3.8-27b. GPUS: one device, eight for the 27B.
# Writes runs/eval-math4-<RUN>/. Model flags are rebuilt from the run name (as fp8_study/eval_mmlu.sh and scale_study/run.sh).
set -euo pipefail
GPUS=$1; LANE=$2; RUN=$3
cd "$(dirname "$0")/../../.."
ROOT=$PWD; M=$ROOT/model
OUT=$ROOT/runs/eval-math4-$RUN
LOAD=$ROOT/runs/$RUN/checkpoints; EVAL_BASE=0; LIMIT=16384; STOP="151645"; EXTRA=""
KL="--delta-rl-kl-control realized --delta-rl-kl-budget 3e-4 --delta-rl-kl-budget-final 3e-5 --delta-rl-kl-budget-steps 300 --delta-rl-kl-alpha-max 100"
CFG=(MODEL_DIR=$M/Qwen3-4B-Base HF_CHECKPOINT=$M/Qwen3-4B-Base PRECISION=bf16 NUM_GPUS=1)
model_cfg() { case "$1" in
  qwen3-4b) ;;
  qwen3-8b) CFG=(MODEL_CFG=qwen3-8B MODEL_DIR=$M/Qwen3-8B-Base HF_CHECKPOINT=$M/Qwen3-8B-Base PRECISION=bf16 NUM_GPUS=1) ;;
  qwen3.5-9b) CFG=(MODEL_CFG=qwen3.5-9B MODEL_DIR=$M/Qwen3.5-9B-Base HF_CHECKPOINT=$M/Qwen3.5-9B-Base PRECISION=bf16 NUM_GPUS=1)
    STOP="248046 248044" ;;
  qwen2.5-math-7b) CFG=(MODEL_CFG=qwen2.5-7B MODEL_DIR=$M/Qwen2.5-Math-7B HF_CHECKPOINT=$M/Qwen2.5-Math-7B PRECISION=bf16 NUM_GPUS=1 TRAIN_RESPONSE_LEN=3072)
    LIMIT=3072; STOP="151645 151643"; EXTRA+=" --rollout-max-context-len 4096 --rollout-max-prompt-len 1000" ;;
  qwen3.8-27b) CFG=(MODEL_CFG=qwen3.5-27B MODEL_DIR=$M/Qwen3.8-27B HF_CHECKPOINT=$M/Qwen3.8-27B PRECISION=bf16 NUM_GPUS=8 OFFLOAD_TRAIN=1 SGLANG_MEM_FRACTION=0.7)
    STOP="248046 248044" ;;
esac; }
case "$RUN" in
  base-qwen3-4b) CFG+=(MODE=full); LOAD=$M/Qwen3-4B-Base; EVAL_BASE=1 ;;
  base-qwen3-4b-fp8) CFG+=(MODE=full PRECISION=fp8 HF_CHECKPOINT=$M/Qwen3-4B-Base-FP8); LOAD=$M/Qwen3-4B-Base; EVAL_BASE=1 ;;
  base-qwen3-8b|base-qwen3.5-9b|base-qwen2.5-math-7b|base-qwen3.8-27b)
    model_cfg ${RUN#base-}; CFG+=(MODE=lora LORA_RANK=1); LOAD=${CFG[1]#MODEL_DIR=}; EVAL_BASE=1; export SLIME_EVAL_BASE_LORA=1 ;;
  scale-*)
    rest=${RUN#scale-}
    case "$rest" in qwen3-4b-*) model_cfg qwen3-4b; rest=${rest#qwen3-4b-} ;;
      qwen3-8b-*) model_cfg qwen3-8b; rest=${rest#qwen3-8b-} ;;
      qwen3.5-9b-*) model_cfg qwen3.5-9b; rest=${rest#qwen3.5-9b-} ;;
      qwen2.5-math-7b-*) model_cfg qwen2.5-math-7b; rest=${rest#qwen2.5-math-7b-} ;;
      qwen3.8-27b-*) model_cfg qwen3.8-27b; rest=${rest#qwen3.8-27b-} ;; esac
    case "$rest" in *-dapo*) CFG+=(ALGO=dapo) ;; *) CFG+=(ALGO=grpo) ;; esac  # suffixes (-a1000, -cs<N>, -klseq) follow the algorithm
    case "$rest" in
      full-*) CFG+=(MODE=full OFFLOAD_TRAIN=1) ;;
      lora-r1-*) CFG+=(MODE=lora LORA_RANK=1); EXTRA+=" $KL" ;;
      lora-r16-*) CFG+=(MODE=lora LORA_RANK=16); EXTRA+=" $KL" ;;
      delta-0.05-*|delta-r1match-*|delta-r16match-*)
        case "$rest" in delta-r1match-*) D=0.0005681819557971597 ;; delta-r16match-*) D=0.009090909090909092 ;; *) D=0.0005 ;; esac
        [[ $RUN == scale-qwen3-8b-delta-r16match-* ]] && D=0.006283967391304348  # LoRA r16's count on Qwen3-8B
        [[ $RUN == scale-qwen3.5-9b-delta-r16match-* ]] && D=0.006255446726280691
        CFG+=(MODE=delta DENSITY=$D DELTA_EXECUTION=adapter); EXTRA+=" $KL"
        # -cs<N>: coordinate seed N (part of the checkpoint metadata that the loader checks)
        [[ $rest =~ -cs([0-9]+) ]] && EXTRA+=" --delta-rl-random-seed ${BASH_REMATCH[1]}" ;;
      logra-r1-*) CFG+=(MODE=full OFFLOAD_TRAIN=1) ;;  # LoGRA edits W in place: the checkpoint is plain weights
      *) echo "eval_ckpt.sh: unknown scale run $RUN" >&2; exit 2 ;;
    esac
    # -det: the run sampled with SGLang deterministic inference; evaluate the same way.
    [[ $rest == *-det* ]] && EXTRA+=" --sglang-enable-deterministic-inference" ;;
  # 4B BF16 LoRA r1 GRPO with the realized-KL controller (2026-10-30; same recipe as scale-qwen3-4b-delta-0.05-grpo).
  qwen3-4b-base-bf16-lora-r1-adapter-klcross-b3e-4-*) CFG+=(MODE=lora LORA_RANK=1); EXTRA+=" $KL" ;;
  *-full-*) CFG+=(MODE=full); [[ $RUN == *fp8* ]] && CFG+=(PRECISION=fp8 HF_CHECKPOINT=$M/Qwen3-4B-Base-FP8) ;;
  # LoGRA edits W in place and refuses to resume its own state; its step-100 checkpoint is plain weights, loaded as full.
  *-logra-r*) CFG+=(MODE=full); [[ $RUN == *fp8* ]] && CFG+=(PRECISION=fp8 HF_CHECKPOINT=$M/Qwen3-4B-Base-FP8) ;;
  *fp8-lora-r16-w8a16-1gpu*) CFG+=(MODE=lora LOW_MEM=1 HF_CHECKPOINT=$M/Qwen3-4B-Base-FP8 TRAIN_RESPONSE_LEN=8192)
    [[ $RUN == *klcross* ]] && EXTRA+=" --delta-rl-kl-control realized --delta-rl-kl-budget 3e-4 --delta-rl-kl-budget-final 3e-5 --delta-rl-kl-budget-steps 300 --delta-rl-kl-alpha-max 100" ;;
  *fp8-delta-adapter*w8a16-1gpu*|delta-rl-rtx4090)
    CFG+=(MODE=delta DENSITY=0.0005 DELTA_EXECUTION=adapter LOW_MEM=1 HF_CHECKPOINT=$M/Qwen3-4B-Base-FP8 TRAIN_RESPONSE_LEN=8192)
    # The RTX 4090 run exists only as its exported adapter: load a same-config
    # reference checkpoint (identical coordinates) and replace its delta values (SLIME_DELTA_RL_OVERRIDE).
    if [[ $RUN == delta-rl-rtx4090 ]]; then
      LOAD=$ROOT/runs/qwen3-4b-base-fp8-delta-adapter-d0.0005-klcross-b3e-4-w8a16-1gpu-r8k-p512-b256-t1.0/checkpoints
      export SLIME_DELTA_RL_OVERRIDE=$M/delta-rl-rtx4090/delta_rl.safetensors
    fi ;;
  *) echo "eval_ckpt.sh: no model configuration for $RUN" >&2; exit 2 ;;
esac
# Several devices in GPUS (a 1-GPU model): one TP-1 SGLang engine per device.
CFG+=(NUM_GPUS=$(awk -F, '{print NF}' <<<"$GPUS"))
YAML=$ROOT/scripts/local/math_eval/eval_$([[ $LIMIT == 3072 ]] && echo 3k || echo 16k).yaml
mkdir -p $OUT
env "${CFG[@]}" ROLLOUT_BATCH_SIZE=32 ROLLOUT_TEMPERATURE=1.0 NUM_ROLLOUT=100 ROLLOUT_GPUS_PER_ENGINE=1 \
  CUDA_VISIBLE_DEVICES=$GPUS RAY_ADDRESS=local RAY_TMPDIR=/tmp/m4e$LANE WANDB_MODE=disabled \
  SLIME_SGLANG_PORT_BASE=$((15000 + LANE * 500)) SLIME_TRAIN_PORT_BASE=$((24000 + LANE * 500)) \
  SLIME_RUN_DIR=$OUT SLIME_EVAL_RESPONSE_LIMIT=$LIMIT SLIME_EVAL_BASE=$EVAL_BASE \
  EVAL_CONFIG=$YAML EXTRA_ARGS="--rollout-stop-token-ids $STOP$EXTRA" \
  bash -c 'exec(){ shift 2; command exec python -m scripts.local.evaluate_checkpoint "$@"; }; source scripts/local/run_qwen3_4b_default.sh "$@"' \
  scripts/local/run_qwen3_4b_default.sh --load $LOAD --no-load-optim --no-load-rng \
  > $OUT/eval-$(date +%Y%m%dT%H%M%S).log 2>&1

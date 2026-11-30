#!/usr/bin/env bash
# Usage: run.sh GPUS LANE MODEL METHOD ALGO [KEY=VALUE ...]
#   MODEL  qwen3-4b | qwen3-8b | qwen3.5-9b | qwen2.5-math-7b | qwen3.8-27b (27B needs 8 devices)
#   METHOD full | lora-r1 | delta-0.05 | logra-r1
#   ALGO   grpo | dapo
# Model/algorithm study, all BF16: 32 prompts x 8, T=1.0, 100 steps, eval/save at 100, one update per rollout.
# Method settings are the 4-GPU study's: Full lr 1e-6; LoRA r1 and Delta 0.05% (adapter) lr 1e-4 with the
# realized cross-estimator KL control (budget 3e-4 -> 3e-5 over 300 steps, alpha <= 100); LoGRA r1 with
# JVP KL control (fd on qwen3.8-27b). Every logged metric (reward, entropy, lengths, truncation, KL/alpha, eval) goes to
# runs/<name>/metrics.jsonl. Waits until GPUS hold no compute process.
set -uo pipefail
GPUS=$1; LANE=$2; MODEL=$3; METHOD=$4; ALGO=$5; shift 5
cd "$(dirname "$0")/../../.."
# KL_BUDGET_X (env) multiplies the realized-KL budget schedule (3e-4 -> 3e-5) and tags -b<X>x.
BX=${KL_BUDGET_X:-1}
KL="--delta-rl-kl-control realized --delta-rl-kl-budget $(python3 -c "print(3e-4*$BX)") --delta-rl-kl-budget-final $(python3 -c "print(3e-5*$BX)") --delta-rl-kl-budget-steps 300 --delta-rl-kl-alpha-max ${ALPHA_MAX:-100}"
case "$METHOD" in
  full)       M=(MODE=full LR=1e-6) ;;
  lora-r1)    M=(MODE=lora LORA_RANK=1 LR=1e-4) ;;
  lora-r16)   M=(MODE=lora LORA_RANK=16 LR=1e-4) ;;  # LoRA alpha 2r (launcher default), as r1
  delta-0.05) M=(MODE=delta DENSITY=0.0005 DELTA_EXECUTION=adapter LR=1e-4) ;;
  # Delta with LoRA r1's trainable count on Qwen3-4B: 2,064,384 of 3,633,315,840 targeted weights (floor(N*density) exact).
  delta-r1match) M=(MODE=delta DENSITY=0.0005681819557971597 DELTA_EXECUTION=adapter LR=1e-4) ;;
  # Delta with LoRA r16's trainable count: 33,030,144 = 16 x 2,064,384 (int(N*density) exact, 0.909%).
  delta-r16match) M=(MODE=delta DENSITY=0.009090909090909092 DELTA_EXECUTION=adapter LR=1e-4) ;;
  logra-r1)   M=(MODE=logra LOGRA_RANK=1 KL_CONTROL=jvp LR=1e-4); KL="" ;;
  *) echo "unknown METHOD $METHOD" >&2; exit 2 ;;
esac
[[ "$METHOD" == full ]] && KL=""
# NOKL=1 (env): no KL step control (plain Adam step at the method's lr); tags -nokl, and KL_BIAS / KL_UNIT are ignored.
# LR_SET (env) overrides the method's learning rate and tags -lr<LR_SET>.
[[ ${NOKL:-0} == 1 ]] && KL=""
[[ -n ${LR_SET:-} ]] && M+=(LR=$LR_SET)
# The unmerged Delta / LoRA plugins need TP=1 engines; one engine per GPU for every adapter method (as the 4-GPU study).
ENGINE=1; [[ "$METHOD" == full ]] && ENGINE=4
STOP="--rollout-stop-token-ids 151645"
case "$MODEL" in
  qwen3-4b) P=(MODEL_CFG=qwen3-4B MODEL_DIR=$PWD/model/Qwen3-4B-Base) ;;
  # Qwen3-8B-Base, the 4B settings (16k responses).
  qwen3-8b) P=(MODEL_CFG=qwen3-8B MODEL_DIR=$PWD/model/Qwen3-8B-Base) ;;
  # Base hybrid decoder; includes DeltaNet projections in both adapter methods.
  qwen3.5-9b)
    P=(MODEL_CFG=qwen3.5-9B MODEL_DIR=$PWD/model/Qwen3.5-9B-Base)
    STOP="--rollout-stop-token-ids 248046 248044" ;;
  # 4096-token context: prompts <= 1000 tokens, responses <= 3072 (SGLang rejects prompt + max_new_tokens >= 4096) in training and evaluation.
  qwen2.5-math-7b)
    P=(MODEL_CFG=qwen2.5-7B MODEL_DIR=$PWD/model/Qwen2.5-Math-7B TRAIN_RESPONSE_LEN=3072
       EVAL_CONFIG=$PWD/scripts/local/scale_study/eval_3k.yaml)
    STOP="--rollout-stop-token-ids 151645 151643 --rollout-max-context-len 4096 --rollout-max-prompt-len 1000" ;;
  # Post-trained only (no Base release); thinking off as for the other models (the launcher passes
  # enable_thinking=false; the template then emits an empty <think></think>). 8 GPUs, trainer offloaded during
  # rollout (colocated SGLang releases its memory during training). LoRA / Delta / LoGRA train every linear of the
  # language model, Gated DeltaNet projections included (as LoGRA's Molt does); they need TP=1, and the unmerged
  # LoRA / Delta SGLang plugins need TP=1 engines (54 GB of weights each, KV in the rest of 0.7 of the card).
  # LoGRA uses the finite-difference KL probe (the JVP probe's HF copy cannot differentiate fla's DeltaNet
  # kernels; the paper's 27B Reasoning-Gym run also used fd). Full needs TP=4 (Adam state does not fit at TP=1).
  qwen3.8-27b)
    P=(MODEL_CFG=qwen3.5-27B MODEL_DIR=$PWD/model/Qwen3.8-27B NUM_GPUS=8 OFFLOAD_TRAIN=1)
    if [[ "$METHOD" == full ]]; then P+=(TP=4)
    else P+=(SGLANG_MEM_FRACTION=0.7); fi
    [[ "$METHOD" == logra-r1 ]] && M+=(KL_CONTROL=fd)
    STOP="--rollout-stop-token-ids 248046 248044" ;;
  *) echo "unknown MODEL $MODEL" >&2; exit 2 ;;
esac
# delta-r16match on Qwen3-8B: LoRA r16 has 43,646,976 parameters there (of 6,945,767,424 targeted weights, 0.628%).
[[ $MODEL == qwen3-8b && $METHOD == delta-r16match ]] && M+=(DENSITY=0.006283967391304348)
# 43,278,336 LoRA r16 parameters / 6,918,504,448 targeted language-model weights.
[[ $MODEL == qwen3.5-9b && $METHOD == delta-r16match ]] && M+=(DENSITY=0.006255446726280691)
# ALPHA_MAX (env) overrides the realized-KL step-scale cap (default 100) and tags the run name.
# CSEED (env) tags the run name -cs<CSEED>. Delta: the random coordinate seed (default 0). LoRA: the seed of the A
# initialisation (--lora-init-seed); --seed 42 and --rollout-seed 42 are unchanged in both.
# DET=1 (env) turns on SGLang deterministic inference (per-sample sampling seeds rollout_seed + i) and tags -det.
# KL_UNIT=sequence (env, LoRA / Delta) budgets the realized KL per response (--delta-rl-kl-real-unit sequence) and tags -klseq.
NAME=scale-$MODEL-$METHOD-$ALGO${ALPHA_MAX:+-a$ALPHA_MAX}${CSEED:+-cs$CSEED}
if [[ -n ${CSEED:-} ]]; then
  case "$METHOD" in delta-*) KL="$KL --delta-rl-random-seed $CSEED" ;; lora-*) KL="$KL --lora-init-seed $CSEED" ;;
    *) echo "CSEED: not supported for $METHOD" >&2; exit 2 ;; esac
fi
if [[ ${NOKL:-0} == 1 ]]; then NAME+=-nokl; KL_UNIT=token; KL_BIAS=0; fi
[[ -n ${LR_SET:-} ]] && NAME+=-lr$LR_SET
if [[ -n ${OUTPUT_CHUNK_SIZE:-} ]]; then
  NAME+=-outchunk${OUTPUT_CHUNK_SIZE}
  KL="$KL --delta-rl-output-chunk-size $OUTPUT_CHUNK_SIZE"
fi
if [[ ${KL_UNIT:-token} == sequence ]]; then NAME+=-klseq; KL="$KL --delta-rl-kl-real-unit sequence"; fi
if [[ ${DET:-0} == 1 ]]; then NAME+=-det; KL="$KL --sglang-enable-deterministic-inference"; fi
[[ -n ${KL_BUDGET_X:-} ]] && NAME+=-b${KL_BUDGET_X}x
# KL_BIAS (env, default 1): alpha = min(alpha_max, alpha_trial sqrt((B + b0) / (max(K_hat, 0) + b0))), b0 = B/3
# (--delta-rl-kl-real-bias) instead of the 2x cap; tags -kb. KL_BIAS=0 restores the old 2x-cap rule.
if [[ ${KL_BIAS:-1} == 1 ]]; then NAME+=-kb; KL="$KL --delta-rl-kl-real-bias"; fi
until [[ -z "$(nvidia-smi -i $GPUS --query-compute-apps=pid --format=csv,noheader)" ]]; do sleep 60; done
mkdir -p runs/$NAME
env ROLLOUT_GPUS_PER_ENGINE=$ENGINE NUM_GPUS=4 "${M[@]}" "${P[@]}" ALGO=$ALGO PRECISION=bf16 \
  ROLLOUT_BATCH_SIZE=32 ROLLOUT_TEMPERATURE=1.0 NUM_ROLLOUT=100 EVAL_INTERVAL=100 SAVE_INTERVAL=100 \
  CUDA_VISIBLE_DEVICES=$GPUS RAY_ADDRESS=local RAY_TMPDIR=/tmp/scale$LANE \
  SLIME_SGLANG_PORT_BASE=$((15000 + LANE * 500)) SLIME_TRAIN_PORT_BASE=$((20000 + LANE * 500)) \
  RUN_NAME=$NAME EXTRA_ARGS="$STOP $KL" "$@" \
  bash scripts/local/run_qwen3_4b_default.sh > runs/$NAME/train-$(date +%Y%m%dT%H%M%S).log 2>&1

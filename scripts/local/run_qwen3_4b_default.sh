#!/usr/bin/env bash
# Default recipe since 2026-10-10 (OpenThoughts-30k, non-thinking).
# MODE=lora (r16/a32, default), MODE=full, or MODE=delta (SELECTION=random|magnitude|wanda|fish, DENSITY=0.009).
# Data, prompt, LR, temperature, advantage
# std normalization, per-sequence loss averaging and AdamW(0.9, 0.999, wd 0) follow the
# U-OPSD/OPSD GRPO baseline (arXiv 2608.06296); kept from the earlier slime recipe:
#   (Megatron "adam" = AdamW: decoupled_weight_decay defaults to True.)
#   REINFORCE + Score Centering top-128, 0/1 boxed-answer reward, one update per rollout,
#   8 prompts x 8 responses per step, 100 steps, save + eval every 50 steps.
# Speed: rollout/eval cap 16k tokens; trainer stays resident (--no-offload-train) with
# SGLang at mem fraction 0.35 and one TP4 rollout engine per 4-GPU run; full activation
# recompute keeps 18k-token microbatches (needed for 16k responses) within memory. LOW_MEM=1 is the
# single-card (24 GB) Delta profile documented below.
# ALGO=dapo switches to DAPO (arXiv 2503.14476): +1/-1 reward with soft overlong punishment
# (scripts/local/dapo_reward.py), dynamic sampling of groups with mixed correctness, token-level loss
# averaging and clip-higher (0.2/0.28; inactive with one update per rollout), no Score Centering.
# MODEL_CFG names scripts/models/<MODEL_CFG>.sh (default qwen3-4B).
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
TRAIN_RESPONSE_LEN="${TRAIN_RESPONSE_LEN:-16384}"
# Prompts per step (8 responses each, one update per rollout).
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-8}"
export PATH="$ROOT/.venv/bin:/root/.local/bin:$PATH"
export PYTHONPATH="$ROOT:$ROOT/third_party/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME=/usr/local/cuda-12.9
if [[ -z "${TRITON_LIBCUDA_PATH:-}" && -f /usr/local/nvidia/lib64/libcuda.so ]]; then
  export TRITON_LIBCUDA_PATH=/usr/local/nvidia/lib64
fi
export CUDA_DEVICE_MAX_CONNECTIONS=1 NCCL_NVLS_ENABLE=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4
export RAY_DEDUP_LOGS=0 TOKENIZERS_PARALLELISM=false
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/slime-default-ray}"
export SGLANG_SIMPLE_SAMPLING_FLASHINFER="${SGLANG_SIMPLE_SAMPLING_FLASHINFER:-1}"
export WANDB_MODE="${WANDB_MODE:-online}"
unset WANDB_SERVICE SGLANG_RETURN_ORIGINAL_LOGPROB
export SLIME_DESTROY_WORLD_PROCESS_GROUP=0
LR="${LR:-5e-6}"
MODE="${MODE:-lora}"
case "${PRECISION:-bf16}" in
  bf16) PRECISION_ARGS=(--bf16 --sglang-dtype bfloat16) ;;
  # 2^32 default initial scale overflows for ~10 updates; 2^16 keeps per-element grads ~0.1-1.
  fp16) PRECISION_ARGS=(--fp16 --sglang-dtype float16 --initial-loss-scale "${INITIAL_LOSS_SCALE:-65536}") ;;
  # FP8 GEMMs (TE blockwise, E4M3) with BF16 master weights; rollout serves HF_CHECKPOINT (an FP8 export, e.g.
  # tools/convert_hf_to_fp8.py --strategy block --block-size 128 128) while Megatron loads MODEL_DIR (BF16).
  fp8) PRECISION_ARGS=(--bf16 --sglang-dtype bfloat16 --fp8-format e4m3 --fp8-recipe blockwise) ;;
  *) echo "PRECISION must be bf16, fp16 or fp8" >&2; exit 2 ;;
esac
RECOMPUTE_ARGS=(--recompute-granularity full --recompute-method uniform --recompute-num-layers 1)
LORA_RANK="${LORA_RANK:-16}"
LORA_ALPHA="${LORA_ALPHA:-$((2 * LORA_RANK))}"
# LOW_MEM=1 (MODE=delta DELTA_EXECUTION=adapter, or MODE=lora with adapter rollout): single-card profile, peaks ~20 GiB on a 24 GB budget with
# TRAIN_RESPONSE_LEN=8192 (Qwen3-4B). FP8-stored base (W8A16 with PRECISION=bf16, FP8 GEMMs with PRECISION=fp8),
# vocabulary log-probs in 1024-token chunks, trainer offloaded during rollout, SGLang KV fixed at
# SGLANG_MAX_TOTAL_TOKENS with capped concurrency and 512-token prefill chunks so retractions stay small.
OFFLOAD_ARGS=(--no-offload-train)
# OFFLOAD_TRAIN=1 moves trainer state off the GPUs during rollout (Qwen3.8-27B).
if [[ "${OFFLOAD_TRAIN:-0}" == 1 ]]; then OFFLOAD_ARGS=(--offload-train); fi
LOW_MEM_ARGS=()
if [[ "${LOW_MEM:-0}" == 1 ]]; then
    if [[ "$MODE" == delta && "${DELTA_EXECUTION:-merged}" == adapter ]]; then
        FP8_BASE_ARG=--delta-rl-fp8-base
    elif [[ "$MODE" == lora && "${LORA_ROLLOUT:-adapter}" == adapter ]]; then
        FP8_BASE_ARG=--lora-fp8-base
    else
        echo "LOW_MEM=1 requires MODE=delta DELTA_EXECUTION=adapter or MODE=lora (adapter rollout)" >&2; exit 2
    fi
    OFFLOAD_ARGS=(--offload-train)
    # KV is capped by --sglang-max-total-tokens; the fraction only has to leave it room on a small card.
    SGLANG_MEM_FRACTION="${SGLANG_MEM_FRACTION:-0.75}"
    MAX_TOKENS_PER_GPU="${MAX_TOKENS_PER_GPU:-$((TRAIN_RESPONSE_LEN + 2048))}"
    LOW_MEM_ARGS=("$FP8_BASE_ARG" --delta-rl-output-chunk-size 1024
      --sglang-max-total-tokens "${SGLANG_MAX_TOTAL_TOKENS:-90000}" --sglang-max-running-requests 32
      --sglang-chunked-prefill-size 512 --sglang-max-prefill-tokens 512 --sglang-schedule-conservativeness 1.5)
    # Offload never destroys single-rank NCCL communicators; one channel shrinks each from ~390 MB to ~11 MB.
    if [[ "${NUM_GPUS:-8}" == 1 ]]; then export NCCL_MAX_NCHANNELS="${NCCL_MAX_NCHANNELS:-1}"; fi
fi
case "$MODE" in
  lora) PARAM_ARGS=(--lora-rank "$LORA_RANK" --lora-alpha "$LORA_ALPHA" --lora-rollout "${LORA_ROLLOUT:-adapter}")
        FUSED='{"SLIME_FUSED_SC":"1","SLIME_FUSED_LORA_PACK":"1"}'; TAG="lora-r${LORA_RANK}" ;;
  full) PARAM_ARGS=(); FUSED='{"SLIME_FUSED_SC":"1"}'; TAG="full" ;;
  delta)
        SELECTION="${SELECTION:-random}"
        DENSITY="${DENSITY:-0.009}"
        PARAM_ARGS=(--delta-rl-density "$DENSITY" --delta-rl-backend "${DELTA_BACKEND:-compact-h2}" --delta-rl-selection "$SELECTION" --delta-rl-execution "${DELTA_EXECUTION:-adapter}")
        if [[ "$SELECTION" == wanda ]]; then
            PARAM_ARGS+=(--delta-rl-wanda-stats "${WANDA_STATS:-$ROOT/runs/wanda-calibration-openthoughts/wanda-calibration.safetensors}")
        elif [[ "$SELECTION" == fish ]]; then
            PARAM_ARGS+=(--delta-rl-fish-stats "${FISH_STATS:-$ROOT/runs/fish-calibration-openthoughts/fish-calibration.safetensors}")
        fi
        SGLANG_MEM_FRACTION="${SGLANG_MEM_FRACTION:-0.25}"
        FUSED='{"SLIME_FUSED_SC":"1"}'; TAG="delta-${SELECTION}-d${DENSITY}" ;;
  logra)
        # LoGRA (arXiv 2610.06647, Molt math.sh settings); KL_CONTROL=fd|diag|off.
        PARAM_ARGS=(--logra-rank "${LOGRA_RANK:-256}" --logra-kl-control "${KL_CONTROL:-fd}")
        SGLANG_MEM_FRACTION="${SGLANG_MEM_FRACTION:-0.25}"
        FUSED='{"SLIME_FUSED_SC":"1"}'; TAG="logra-r${LOGRA_RANK:-256}-kl${KL_CONTROL:-fd}" ;;
  *) echo "MODE must be lora, full, delta or logra" >&2; exit 2 ;;
esac
case "${ALGO:-grpo}" in
  grpo) ALGO_ARGS=(--use-score-centering --score-centering-top-k 128 --pg-loss-type reinforce) ;;
  dapo) ALGO_ARGS=(--pg-loss-type ppo --eps-clip 0.2 --eps-clip-high 0.28 --calculate-per-token-loss
          --custom-reward-post-process-path scripts.local.dapo_reward.dapo_reward_post_process
          --dynamic-sampling-filter-path slime.rollout.filter_hub.dynamic_sampling_filters.check_reward_nonzero_std) ;;
  *) echo "ALGO must be grpo or dapo" >&2; exit 2 ;;
esac
NAME="${RUN_NAME:-qwen3-4b-default-${TAG}-lr${LR}}"
export SLIME_RUN_DIR="${SLIME_RUN_DIR:-$ROOT/runs/$NAME}"
export TENSORBOARD_DIR="$SLIME_RUN_DIR/tensorboard"
mkdir -p "$SLIME_RUN_DIR" "$RAY_TMPDIR"
# MODEL_DIR selects the HF checkpoint (same Qwen3-4B architecture, e.g. Qwen3-4B-Instruct-2507);
# its rope_theta differs (5e6 vs 1e6), so read it from the checkpoint config.
MODEL_DIR="${MODEL_DIR:-$ROOT/model/Qwen3-4B}"
# transformers>=5 writes rope_theta under rope_parameters (e.g. LLaMA-Factory SFT exports).
# Vision-language checkpoints (Qwen3.5/3.8) keep it under text_config.
MODEL_ARGS_ROTARY_BASE=$(python -c "import json,sys; c=json.load(open(sys.argv[1])); c=c.get('text_config', c); print(int(c.get('rope_theta') or c['rope_parameters']['rope_theta']))" "$MODEL_DIR/config.json")
source "scripts/models/${MODEL_CFG:-qwen3-4B}.sh"
# Some model files hard-code --rotary-base; the checkpoint's value wins (argparse keeps the last).
MODEL_ARGS+=(--rotary-base "$MODEL_ARGS_ROTARY_BASE")
LOAD="$MODEL_DIR"
if [[ -f "$SLIME_RUN_DIR/checkpoints/latest_checkpointed_iteration.txt" ]]; then
    LOAD="$SLIME_RUN_DIR/checkpoints"
fi
# TP>1 only for Full (Delta-RL, LoRA and LoGRA require TP=1); Qwen3.8-27B Full uses TP=4.
TP_ARGS=(--tensor-model-parallel-size "${TP:-1}")
if [[ "${TP:-1}" != 1 ]]; then TP_ARGS+=(--sequence-parallel); fi
EVAL_ARGS=(--skip-eval-before-train)
# EVAL_BEFORE_TRAIN=1 records the shared step-0 base evaluation once.
if [[ "${EVAL_BEFORE_TRAIN:-0}" == 1 ]]; then EVAL_ARGS=(); fi
WANDB_ARGS=()
if [[ "$WANDB_MODE" != disabled ]]; then
    WANDB_ARGS=(--use-wandb --wandb-mode "$WANDB_MODE" --disable-wandb-random-suffix
      --wandb-project slime-qwen3-4b-default --wandb-group "$NAME"
      ${WANDB_TEAM:+--wandb-team "$WANDB_TEAM"} --wandb-dir "$SLIME_RUN_DIR/tracking")
fi
exec python train.py \
  --actor-num-nodes 1 --actor-num-gpus-per-node "${NUM_GPUS:-8}" --colocate "${OFFLOAD_ARGS[@]}" \
  "${MODEL_ARGS[@]}" "${PARAM_ARGS[@]}" "${LOW_MEM_ARGS[@]}" \
  --hf-checkpoint "${HF_CHECKPOINT:-$MODEL_DIR}" --load "$LOAD" \
  --save "$SLIME_RUN_DIR/checkpoints" --save-interval "${SAVE_INTERVAL:-50}" \
  --prompt-data "$ROOT/data/openthoughts-math-30k-opsd/openthoughts-math-30k.jsonl" \
  --input-key prompt --label-key label --apply-chat-template --rollout-shuffle \
  --apply-chat-template-kwargs '{"enable_thinking": false}' \
  --rm-type math --num-rollout "${NUM_ROLLOUT:-100}" --rollout-batch-size "$ROLLOUT_BATCH_SIZE" --n-samples-per-prompt 8 \
  --rollout-max-response-len "$TRAIN_RESPONSE_LEN" --rollout-temperature "${ROLLOUT_TEMPERATURE:-1.2}" --rollout-top-p 1.0 --rollout-top-k -1 \
  --global-batch-size "$((ROLLOUT_BATCH_SIZE * 8))" --num-steps-per-rollout 1 --balance-data \
  --eval-interval "${EVAL_INTERVAL:-50}" "${EVAL_ARGS[@]}" --eval-config "${EVAL_CONFIG:-$ROOT/scripts/local/eval_default.yaml}" \
  --custom-eval-rollout-log-function-path scripts.local.metrics.log_eval \
  "${TP_ARGS[@]}" --pipeline-model-parallel-size 1 \
  --context-parallel-size 1 --expert-model-parallel-size 1 --expert-tensor-parallel-size 1 \
  "${RECOMPUTE_ARGS[@]}" \
  --use-dynamic-batch-size --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-18432}" \
  --advantage-estimator grpo "${ALGO_ARGS[@]}" \
  --entropy-coef 0 --kl-coef 0 --kl-loss-coef 0 \
  --optimizer adam --lr "$LR" --lr-decay-style constant --weight-decay 0 \
  --adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8 --clip-grad 1.0 \
  --rollout-num-gpus-per-engine "${ROLLOUT_GPUS_PER_ENGINE:-4}" --sglang-mem-fraction-static "${SGLANG_MEM_FRACTION:-0.35}" \
  --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32 \
  --attention-softmax-in-fp32 --attention-backend flash "${PRECISION_ARGS[@]}" --seed 42 --rollout-seed 42 \
  --use-tensorboard --tb-project-name qwen3-4b-default --tb-experiment-name "$NAME" \
  --train-env-vars "$FUSED" \
  "${WANDB_ARGS[@]}" ${EXTRA_ARGS:-} \
  "$@"

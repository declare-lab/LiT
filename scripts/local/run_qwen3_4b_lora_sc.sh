#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
ROOT=$PWD
export PATH="$ROOT/.venv/bin:/root/.local/bin:$PATH"
export PYTHONPATH="$ROOT:$ROOT/third_party/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME=/usr/local/cuda-12.9
if [[ -z "${TRITON_LIBCUDA_PATH:-}" && -f /usr/local/nvidia/lib64/libcuda.so ]]; then
  export TRITON_LIBCUDA_PATH=/usr/local/nvidia/lib64
fi
export CUDA_DEVICE_MAX_CONNECTIONS=1
export NCCL_NVLS_ENABLE=1
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=4
export RAY_DEDUP_LOGS=0
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/slime-lora-ray}"
export TOKENIZERS_PARALLELISM=false
export WANDB_MODE="${WANDB_MODE:-disabled}"
# A standalone driver must own its service, not inherit a short-lived client's socket.
unset WANDB_SERVICE
# Avoid the WORLD destruction path implicated in the previous long-run hang.
export SLIME_DESTROY_WORLD_PROCESS_GROUP=0
unset SGLANG_RETURN_ORIGINAL_LOGPROB
LORA_RANK="${LORA_RANK:-64}"
export SLIME_RUN_DIR="${SLIME_RUN_DIR:-$ROOT/runs/qwen3-4b-lora-r${LORA_RANK}-sc}"
export TENSORBOARD_DIR="$SLIME_RUN_DIR/tensorboard"
mkdir -p "$SLIME_RUN_DIR" "$RAY_TMPDIR"
source scripts/models/qwen3-4B.sh
LOAD="$ROOT/model/Qwen3-4B"
if [[ -f "$SLIME_RUN_DIR/checkpoints/latest_checkpointed_iteration.txt" ]]; then
    LOAD="$SLIME_RUN_DIR/checkpoints"
fi
LORA_ARGS=(--lora-rank "$LORA_RANK")
OPERATOR_ARGS=()
if [[ "$LORA_RANK" -gt 0 ]]; then
    OPERATOR_ARGS=(
      --train-env-vars '{"SLIME_FUSED_SC":"1","SLIME_FUSED_LORA_PACK":"1"}'
      --custom-megatron-before-train-step-hook-path scripts.local.operator_training.before_train
    )
fi
if [[ -n "${LORA_ALPHA:-}" ]]; then LORA_ARGS+=(--lora-alpha "$LORA_ALPHA"); fi
if [[ -n "${LORA_RANK_PATTERN:-}" ]]; then LORA_ARGS+=(--lora-rank-pattern "$LORA_RANK_PATTERN"); fi
case "${TRAIN_RECOMPUTE:-full}" in
  full) RECOMPUTE_ARGS=(--recompute-granularity full --recompute-method uniform --recompute-num-layers 1) ;;
  none) RECOMPUTE_ARGS=() ;;
  *) echo "TRAIN_RECOMPUTE must be full or none" >&2; exit 2 ;;
esac
exec python train.py \
  --actor-num-nodes 1 --actor-num-gpus-per-node 8 --colocate \
  "${MODEL_ARGS[@]}" "${LORA_ARGS[@]}" \
  --hf-checkpoint "$ROOT/model/Qwen3-4B" --load "$LOAD" \
  --save "$SLIME_RUN_DIR/checkpoints" --save-interval 100 \
  --prompt-data "$ROOT/data/dapo-math-17k/dapo-math-17k.jsonl" \
  --input-key prompt --label-key label --apply-chat-template --rollout-shuffle \
  --rm-type deepscaler --num-rollout 100 --rollout-batch-size 32 --n-samples-per-prompt 8 \
  --rollout-max-response-len 8192 --rollout-temperature 1.0 --rollout-top-p 1.0 --rollout-top-k -1 \
  --global-batch-size 256 --num-steps-per-rollout 1 --balance-data \
  --eval-interval 100 --eval-config "$ROOT/scripts/local/eval.yaml" \
  --custom-eval-rollout-log-function-path scripts.local.metrics.log_eval \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --context-parallel-size 1 --expert-model-parallel-size 1 --expert-tensor-parallel-size 1 \
  "${RECOMPUTE_ARGS[@]}" \
  --use-dynamic-batch-size --max-tokens-per-gpu 9216 \
  --advantage-estimator grpo --disable-grpo-std-normalization \
  --use-score-centering --score-centering-top-k 128 --pg-loss-type reinforce \
  --calculate-per-token-loss --entropy-coef 0 --kl-coef 0 --kl-loss-coef 0 \
  --optimizer adam --lr "${LORA_LR:-1e-5}" --lr-decay-style constant --weight-decay 0 \
  --adam-beta1 0.9 --adam-beta2 0.98 \
  --rollout-num-gpus-per-engine 2 --sglang-mem-fraction-static 0.7 --sglang-dtype bfloat16 \
  --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32 \
  --attention-softmax-in-fp32 --attention-backend flash --bf16 --seed 42 --rollout-seed 42 \
  --use-tensorboard --tb-project-name qwen3-4b --tb-experiment-name "lora-r${LORA_RANK}-sc" \
  "${OPERATOR_ARGS[@]}" \
  "$@"

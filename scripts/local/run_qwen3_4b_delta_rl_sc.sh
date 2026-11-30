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
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/slime-delta-rl-ray}"
export TOKENIZERS_PARALLELISM=false
export SGLANG_SIMPLE_SAMPLING_FLASHINFER="${SGLANG_SIMPLE_SAMPLING_FLASHINFER:-1}"
export WANDB_MODE="${WANDB_MODE:-online}"
# A standalone driver must own its service, not inherit a short-lived client's socket.
unset WANDB_SERVICE
# Avoid the WORLD destruction path implicated in the previous long-run hang.
export SLIME_DESTROY_WORLD_PROCESS_GROUP=0
unset SGLANG_RETURN_ORIGINAL_LOGPROB
DELTA_DENSITY="${DELTA_DENSITY:-0.003}"
DELTA_LR="${DELTA_LR:-5e-5}"
export SLIME_RUN_DIR="${SLIME_RUN_DIR:-$ROOT/runs/qwen3-4b-delta-rl-d${DELTA_DENSITY}-lr${DELTA_LR}-sc}"
export TENSORBOARD_DIR="$SLIME_RUN_DIR/tensorboard"
mkdir -p "$SLIME_RUN_DIR" "$RAY_TMPDIR"
source scripts/models/qwen3-4B.sh
LOAD="$ROOT/model/Qwen3-4B"
if [[ -f "$SLIME_RUN_DIR/checkpoints/latest_checkpointed_iteration.txt" ]]; then
    LOAD="$SLIME_RUN_DIR/checkpoints"
fi
case "${TRAIN_RECOMPUTE:-none}" in
  full) RECOMPUTE_ARGS=(--recompute-granularity full --recompute-method uniform --recompute-num-layers 1) ;;
  none) RECOMPUTE_ARGS=() ;;
  *) echo "TRAIN_RECOMPUTE must be full or none" >&2; exit 2 ;;
esac
case "${TRAIN_OFFLOAD:-false}" in
  false) OFFLOAD_ARGS=(--no-offload-train) ;;
  true) OFFLOAD_ARGS=(--offload-train) ;;
  *) echo "TRAIN_OFFLOAD must be true or false" >&2; exit 2 ;;
esac
WANDB_ARGS=()
if [[ "$WANDB_MODE" != disabled ]]; then
    WANDB_ARGS=(--use-wandb --wandb-mode "$WANDB_MODE" --disable-wandb-random-suffix
      --wandb-project slime-qwen3-4b-grpo-sc --wandb-group delta-rl
      ${WANDB_TEAM:+--wandb-team "$WANDB_TEAM"})
fi
exec python train.py \
  --actor-num-nodes 1 --actor-num-gpus-per-node 8 --colocate \
  "${OFFLOAD_ARGS[@]}" \
  "${MODEL_ARGS[@]}" \
  --delta-rl-density "$DELTA_DENSITY" --delta-rl-backend compact-h2 \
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
  --optimizer adam --lr "$DELTA_LR" --lr-decay-style constant --weight-decay 0.1 \
  --adam-beta1 0.9 --adam-beta2 0.98 \
  --rollout-num-gpus-per-engine "${ROLLOUT_GPUS_PER_ENGINE:-1}" --sglang-mem-fraction-static 0.7 --sglang-dtype bfloat16 \
  --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32 \
  --attention-softmax-in-fp32 --attention-backend flash --bf16 --seed 42 --rollout-seed 42 \
  --use-tensorboard --tb-project-name qwen3-4b --tb-experiment-name "delta-rl-d${DELTA_DENSITY}-lr${DELTA_LR}-sc" \
  --train-env-vars '{"SLIME_FUSED_SC":"1"}' \
  "${WANDB_ARGS[@]}" \
  "$@"

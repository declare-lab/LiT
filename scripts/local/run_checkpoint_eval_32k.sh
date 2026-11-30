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
export TOKENIZERS_PARALLELISM=false
export SLIME_DESTROY_WORLD_PROCESS_GROUP=0
export SLIME_SGLANG_PORT_BASE=25000
export SLIME_TRAIN_PORT_BASE=26000
unset SGLANG_RETURN_ORIGINAL_LOGPROB
source scripts/models/qwen3-4B.sh
exec python -m scripts.local.evaluate_checkpoint \
  --actor-num-nodes 1 --actor-num-gpus-per-node 4 --colocate \
  "${MODEL_ARGS[@]}" \
  --hf-checkpoint "$ROOT/model/Qwen3-4B" \
  --prompt-data "$ROOT/data/dapo-math-17k/dapo-math-17k.jsonl" \
  --input-key prompt --label-key label --apply-chat-template --rollout-shuffle \
  --rm-type deepscaler --num-rollout 100 --rollout-batch-size 32 --n-samples-per-prompt 8 \
  --rollout-max-response-len 8192 --rollout-temperature 1.0 --rollout-top-p 1.0 --rollout-top-k -1 \
  --global-batch-size 256 --num-steps-per-rollout 1 --balance-data \
  --eval-interval 100 --skip-eval-before-train --eval-config "$ROOT/scripts/local/eval_32k.yaml" \
  --custom-eval-rollout-log-function-path scripts.local.metrics.log_eval \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 \
  --context-parallel-size 1 --expert-model-parallel-size 1 --expert-tensor-parallel-size 1 \
  --use-dynamic-batch-size --max-tokens-per-gpu 9216 \
  --advantage-estimator grpo --disable-grpo-std-normalization \
  --use-score-centering --score-centering-top-k 128 --pg-loss-type reinforce \
  --calculate-per-token-loss --entropy-coef 0 --kl-coef 0 --kl-loss-coef 0 \
  --optimizer adam --lr 1e-6 --lr-decay-style constant --weight-decay 0.1 \
  --adam-beta1 0.9 --adam-beta2 0.98 \
  --sglang-mem-fraction-static 0.7 --sglang-dtype bfloat16 \
  --sglang-router-port 28000 \
  --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32 \
  --attention-softmax-in-fp32 --attention-backend flash --bf16 --seed 42 --rollout-seed 42 \
  --no-load-optim --no-load-rng "$@"

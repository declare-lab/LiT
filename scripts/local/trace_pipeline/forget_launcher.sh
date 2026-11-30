#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../../.."
ROOT=$PWD
MODE=$1; LR=$2; GPU=$3; LANE=$4
: "${FORGET_SEQUENCE:?}" "${FORGET_DATA:?}"
export PATH="$ROOT/.venv/bin:$PATH" PYTHONPATH="$ROOT:$ROOT/third_party/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME=/usr/local/cuda-12.9 TRITON_LIBCUDA_PATH=/usr/local/nvidia/lib64
export CUDA_DEVICE_MAX_CONNECTIONS=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 RAY_DEDUP_LOGS=0 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=$GPU RAY_ADDRESS=local RAY_TMPDIR=/tmp/trace_pipeline_forget$LANE
export WANDB_MODE=offline SLIME_DESTROY_WORLD_PROCESS_GROUP=0 SLIME_RESIDENT_DP=4 RAW_SFT=1
export SLIME_SGLANG_PORT_BASE=$((40000 + LANE * 1000)) SLIME_TRAIN_PORT_BASE=$((20000 + LANE * 2000))
(( SLIME_TRAIN_PORT_BASE > 0 && SLIME_TRAIN_PORT_BASE + 1000 <= 65535 ))
(( SLIME_SGLANG_PORT_BASE > 0 && SLIME_SGLANG_PORT_BASE + 1000 <= 65535 ))
export SLIME_RUN_DIR=$FORGET_SEQUENCE/A TENSORBOARD_DIR=$FORGET_SEQUENCE/A/tensorboard
export SLIME_SFT_TEST_DATA=$FORGET_DATA/A/test.jsonl
mkdir -p "$SLIME_RUN_DIR" "$RAY_TMPDIR"
MODEL_DIR=${INIT_DIR:?}
case "$MODE" in
  lora) PARAM_ARGS=(--lora-rank 1 --lora-alpha 2 --lora-init-seed 42) ;;
  delta) PARAM_ARGS=(--delta-rl-density "${DENSITY:?}" --delta-rl-backend compact-h2
         --delta-rl-selection random --delta-rl-execution merged --delta-rl-random-seed 42) ;;
  *) exit 2 ;;
esac
MODEL_ARGS_ROTARY_BASE=$(python -c 'import json,sys; c=json.load(open(sys.argv[1])); c=c.get("text_config",c); print(int(c.get("rope_theta") or c["rope_parameters"]["rope_theta"]))' "$MODEL_DIR/config.json")
source "scripts/models/${MODEL_CFG:?}.sh"
MODEL_ARGS+=(--rotary-base "$MODEL_ARGS_ROTARY_BASE")
python -m scripts.local.trace_pipeline.forget_train \
  --actor-num-nodes 1 --actor-num-gpus-per-node 4 --colocate --no-offload-train \
  "${MODEL_ARGS[@]}" "${PARAM_ARGS[@]}" --hf-checkpoint "$MODEL_DIR" --load "$MODEL_DIR" \
  --rollout-function-path scripts.local.trace_pipeline.forget_rollout.generate_rollout \
  --prompt-data "$FORGET_DATA/A/train.jsonl" --input-key messages \
  --num-rollout 100 --rollout-batch-size 100 --n-samples-per-prompt 1 --global-batch-size 100 \
  --loss-type sft_loss --calculate-per-token-loss --disable-compute-advantages-and-returns --debug-train-only \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --expert-model-parallel-size 1 --expert-tensor-parallel-size 1 \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
  --use-dynamic-batch-size --max-tokens-per-gpu 12288 \
  --optimizer adam --lr "$LR" --lr-decay-style constant --weight-decay 0 \
  --adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8 --clip-grad 1.0 \
  --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32 \
  --attention-softmax-in-fp32 --attention-backend flash --bf16 --seed 42 --rollout-seed 42 \
  --save "$FORGET_SEQUENCE/A/state" --save-interval 100000 --save-adapter-only \
  --use-tensorboard --tb-project-name two-task-forgetting --tb-experiment-name "$MODE" \
  > "$FORGET_SEQUENCE/train.log" 2>&1

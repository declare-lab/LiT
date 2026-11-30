#!/usr/bin/env bash
# One SFT run of the LoRA Without Regret batch-size replication on Qwen3-4B-Base (usage: run_sft.sh MODE BATCH LR GPU LANE [EXAMPLES]).
# MODE = full | lora (r16/a32) | delta (random 0.9%, merged; same parameter count as LoRA r16). One epoch over the
# 10240 training conversations of prepare_data.py at a constant LR (AdamW 0.9/0.999, wd 0, clip 1.0, no warmup), no
# step-size control; test NLL on the 512 held-out conversations before training and every 640 examples
# (runs/sft-batch-<MODE>-b<BATCH>-lr<LR>/test_nll.jsonl). EXAMPLES < 10240 stops after EXAMPLES conversations (the same shuffled prefix for every run)
# (LR sweeps; run name gets -n<EXAMPLES>).
set -euo pipefail
MODE=$1; BATCH=$2; LR=$3; GPU=$4; LANE=$5; EXAMPLES=${6:-10240}
# LORA_RANK (default 16, alpha fixed at 32 as in LoRA Without Regret) and DENSITY (default 0.009) change the budget.
LORA_RANK=${LORA_RANK:-16}; DENSITY=${DENSITY:-0.009}
# SFT_DATA: data/<dir> with train.jsonl / test.jsonl (default sft-openthoughts-10k; sft-multitask from
# prepare_multitask.py, which with its sft-mt-* variants also switches the loss to the per-sample mean so every
# task weighs the same).
SFT_DATA=${SFT_DATA:-sft-openthoughts-10k}
# NO_SHUFFLE=1 keeps train.jsonl order (sequential rounds, e.g. sft-simpleqa-seq).
SHUFFLE_ARGS=(--rollout-shuffle); [[ ${NO_SHUFFLE:-0} == 1 ]] && SHUFFLE_ARGS=()
# Sequential rounds (seq_rounds.sh): INIT_DIR starts from a merged HF checkpoint, SAVE_HF merges this run's adapter
# into the weights and exports it at the end, SEED / DELTA_SEED draw a fresh LoRA init / coordinate set, RUN_NAME names
# the run directory.
SAVE_ARGS=(); [[ -n ${SAVE_HF:-} ]] && SAVE_ARGS=(--save-hf "$SAVE_HF" --save "$SAVE_HF.megatron" --save-interval 100000)
[[ ${SAVE_ADAPTER_ONLY:-0} == 1 ]] && SAVE_ARGS+=(--save-adapter-only)
SEED=${SEED:-42}
cd "$(dirname "$0")/../../.."
ROOT=$PWD
LOSS_ARGS=(--calculate-per-token-loss); [[ $SFT_DATA == sft-multitask || $SFT_DATA == sft-mt-* ]] && LOSS_ARGS=()
case "$MODE" in
  full) PARAM_ARGS=() ;;
  lora) PARAM_ARGS=(--lora-rank "$LORA_RANK" --lora-alpha 32) ;;
  delta) PARAM_ARGS=(--delta-rl-density "$DENSITY" --delta-rl-backend compact-h2 --delta-rl-selection random --delta-rl-execution merged
         --delta-rl-random-seed "${DELTA_SEED:-0}") ;;
  *) echo "MODE must be full, lora or delta" >&2; exit 2 ;;
esac
NAME=sft-batch-$MODE; [[ $SFT_DATA == sft-multitask ]] && NAME=sft-mt-$MODE
[[ $SFT_DATA == sft-simpleqa* ]] && NAME=${SFT_DATA}-$MODE; [[ $MODE == lora && $LORA_RANK != 16 ]] && NAME+=-r$LORA_RANK
[[ $MODE == delta && $DENSITY != 0.009 ]] && NAME+=-d$DENSITY
NAME+=-b$BATCH-lr$LR; TEST_EVERY=${TEST_EVERY_STEPS:-$(( BATCH >= 640 ? 1 : 640 / BATCH ))}
if (( EXAMPLES < 10240 )) && [[ $SFT_DATA != sft-simpleqa* ]]; then NAME+=-n$EXAMPLES; fi
NAME=${RUN_NAME:-$NAME}
export SLIME_RUN_DIR=$ROOT/runs/$NAME TENSORBOARD_DIR=$ROOT/runs/$NAME/tensorboard
export SLIME_SFT_TEST_DATA=$ROOT/data/$SFT_DATA/test.jsonl SLIME_SFT_TEST_INTERVAL=$TEST_EVERY
export PATH="$ROOT/.venv/bin:$PATH" PYTHONPATH="$ROOT:$ROOT/third_party/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME=/usr/local/cuda-12.9 TRITON_LIBCUDA_PATH=/usr/local/nvidia/lib64
export CUDA_DEVICE_MAX_CONNECTIONS=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 RAY_DEDUP_LOGS=0 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=$GPU RAY_ADDRESS=local RAY_TMPDIR=/tmp/sft$LANE WANDB_MODE=offline SLIME_DESTROY_WORLD_PROCESS_GROUP=0
export SLIME_SGLANG_PORT_BASE=$((15000 + LANE * 500)) SLIME_TRAIN_PORT_BASE=$((20000 + LANE * 500))
mkdir -p "$SLIME_RUN_DIR" "$RAY_TMPDIR"
MODEL_DIR=${INIT_DIR:-$ROOT/model/Qwen3-4B-Base}
MODEL_ARGS_ROTARY_BASE=$(python -c "import json,sys; print(int(json.load(open(sys.argv[1]))['rope_theta']))" "$MODEL_DIR/config.json")
source scripts/models/qwen3-4B.sh
python train.py \
  --actor-num-nodes 1 --actor-num-gpus-per-node 1 --colocate --no-offload-train \
  "${MODEL_ARGS[@]}" "${PARAM_ARGS[@]}" \
  --hf-checkpoint "$MODEL_DIR" --load "$MODEL_DIR" \
  --rollout-function-path "${ROLLOUT_FN:-slime.rollout.sft_rollout.generate_rollout}" \
  --prompt-data "$ROOT/data/$SFT_DATA/train.jsonl" --input-key messages "${SHUFFLE_ARGS[@]}" \
  --num-rollout $((EXAMPLES / BATCH)) --rollout-batch-size "$BATCH" --n-samples-per-prompt 1 --global-batch-size "$BATCH" \
  --loss-type sft_loss "${LOSS_ARGS[@]}" --disable-compute-advantages-and-returns --debug-train-only \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --expert-model-parallel-size 1 --expert-tensor-parallel-size 1 \
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1 \
  --use-dynamic-batch-size --max-tokens-per-gpu 12288 \
  --optimizer adam --lr "$LR" --lr-decay-style constant --weight-decay 0 \
  --adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8 --clip-grad 1.0 \
  --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32 \
  --attention-softmax-in-fp32 --attention-backend flash --bf16 --seed "$SEED" --rollout-seed 42 \
  "${SAVE_ARGS[@]}" \
  --use-tensorboard --tb-project-name sft-batch --tb-experiment-name "$NAME" \
  --use-wandb --wandb-mode offline --disable-wandb-random-suffix --wandb-project slime-sft-batch --wandb-group "$NAME" \
  ${WANDB_TEAM:+--wandb-team "$WANDB_TEAM"} --wandb-dir "$SLIME_RUN_DIR/tracking" \
  > "$SLIME_RUN_DIR/train-$(date +%Y%m%dT%H%M%S).log" 2>&1

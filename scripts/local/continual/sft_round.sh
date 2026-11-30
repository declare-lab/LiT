#!/usr/bin/env bash
# One continual-learning SFT round on one GPU (usage: sft_round.sh MODE BATCH LR GPU LANE EXAMPLES).
# The training setup of scripts/local/sft_batch/run_sft.sh (slime SFT, Megatron, TP=1, constant LR, AdamW 0.9/0.999,
# wd 0, clip 1.0, per-token loss, no warmup), with the knobs the continual benchmarks need, all from the environment:
#   SFT_DATA   data/<dir> with train.jsonl / test.jsonl (test NLL every TEST_EVERY_STEPS rollouts)   [required]
#   RUN_NAME   runs/<RUN_NAME>                                                                  [required]
#   INIT_DIR   HF checkpoint to start from;  SAVE_HF  merge the adapter and export HF here at the end
#   ROLLOUT_FN rollout function (default slime.rollout.sft_rollout.generate_rollout = chat template;
#              scripts.local.continual.raw_sft_rollout.generate_rollout = raw text for base models)
#   TOOL_KEY   JSON key of the tool list rendered by the chat template (ToolBench);  MAX_TOKENS_PER_GPU (16384)
#   RECOMPUTE  1 = full activation recomputation (default off)
#   LORA_RANK (1), DENSITY (0.0005), SEED (42), DELTA_SEED (0)
#   LOAD_DIR   Megatron checkpoint (an earlier round's $SAVE_HF.megatron) to continue from instead of INIT_DIR: its
#              weights (for LoRA the frozen base and the adapter) are loaded with a fresh optimizer, iteration 0 and the
#              data from the start (--finetune --no-load-optim --no-load-rng); INIT_DIR stays the --hf-checkpoint
#              (for LoRA, the base the checkpoint was trained on)
# MODE = full | lora (alpha 32) | delta (random coordinates, merged execution, new set per DELTA_SEED).
set -euo pipefail
MODE=$1; BATCH=$2; LR=$3; GPU=$4; LANE=$5; EXAMPLES=$6
cd "$(dirname "$0")/../../.."
ROOT=$PWD
: "${SFT_DATA:?}" "${RUN_NAME:?}"
case "$MODE" in
  full) PARAM_ARGS=() ;;
  lora) PARAM_ARGS=(--lora-rank "${LORA_RANK:-1}" --lora-alpha 32) ;;
  delta)
    SELECTION="${SELECTION:-random}"
    PARAM_ARGS=(--delta-rl-density "${DENSITY:-0.0005}" --delta-rl-backend compact-h2 --delta-rl-selection "$SELECTION"
      --delta-rl-execution merged --delta-rl-random-seed "${DELTA_SEED:-0}")
    [[ "$SELECTION" == wanda ]] && PARAM_ARGS+=(--delta-rl-wanda-stats "${WANDA_STATS:?WANDA_STATS required for wanda}")
    [[ "$SELECTION" == fish ]] && PARAM_ARGS+=(--delta-rl-fish-stats "${FISH_STATS:?FISH_STATS required for fish}") ;;
  *) echo "MODE must be full, lora or delta" >&2; exit 2 ;;
esac
SAVE_ARGS=(); [[ -n ${SAVE_HF:-} ]] && SAVE_ARGS=(--save-hf "$SAVE_HF" --save "$SAVE_HF.megatron" --save-interval 100000)
[[ ${SAVE_ADAPTER_ONLY:-0} == 1 ]] && SAVE_ARGS+=(--save-adapter-only)
TOOL_ARGS=(); [[ -n ${TOOL_KEY:-} ]] && TOOL_ARGS=(--tool-key "$TOOL_KEY")
export SLIME_RUN_DIR=$ROOT/runs/$RUN_NAME TENSORBOARD_DIR=$ROOT/runs/$RUN_NAME/tensorboard
export SLIME_SFT_TEST_DATA=$ROOT/data/$SFT_DATA/test.jsonl SLIME_SFT_TEST_INTERVAL=${TEST_EVERY_STEPS:-50}
export PATH="$ROOT/.venv/bin:$PATH" PYTHONPATH="$ROOT:$ROOT/third_party/Megatron-LM${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_HOME=/usr/local/cuda-12.9 TRITON_LIBCUDA_PATH=/usr/local/nvidia/lib64
export CUDA_DEVICE_MAX_CONNECTIONS=1 PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 RAY_DEDUP_LOGS=0 TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=$GPU RAY_ADDRESS=local RAY_TMPDIR=/tmp/sft$LANE WANDB_MODE=offline SLIME_DESTROY_WORLD_PROCESS_GROUP=0
export SLIME_SGLANG_PORT_BASE=$((15000 + LANE * 500)) SLIME_TRAIN_PORT_BASE=$((20000 + LANE * 500))
mkdir -p "$SLIME_RUN_DIR" "$RAY_TMPDIR"
MODEL_DIR=${INIT_DIR:-$ROOT/model/Qwen3-4B-Base}
MODEL_ARGS_ROTARY_BASE=$(python -c "import json,sys; c=json.load(open(sys.argv[1])); c=c.get('text_config',c); print(int(c.get('rope_theta') or c['rope_parameters']['rope_theta']))" "$MODEL_DIR/config.json")
# No activation recomputation by default (peak 33 GB with it at 12288 tokens; RECOMPUTE=1 restores it).
RECOMPUTE_ARGS=(); [[ ${RECOMPUTE:-0} == 1 ]] && RECOMPUTE_ARGS=(--recompute-granularity full --recompute-method uniform --recompute-num-layers 1)
LOAD_ARGS=(--load "$MODEL_DIR")
[[ -n ${LOAD_DIR:-} ]] && LOAD_ARGS=(--load "$LOAD_DIR" --finetune --no-load-optim --no-load-rng --start-rollout-id 0)
source "scripts/models/${MODEL_CFG:-qwen3-4B}.sh"
MODEL_ARGS+=(--rotary-base "$MODEL_ARGS_ROTARY_BASE")
python train.py \
  --actor-num-nodes 1 --actor-num-gpus-per-node 1 --colocate --no-offload-train \
  "${MODEL_ARGS[@]}" "${PARAM_ARGS[@]}" \
  --hf-checkpoint "$MODEL_DIR" "${LOAD_ARGS[@]}" \
  --rollout-function-path "${ROLLOUT_FN:-slime.rollout.sft_rollout.generate_rollout}" \
  --prompt-data "$ROOT/data/$SFT_DATA/train.jsonl" --input-key messages "${TOOL_ARGS[@]}" \
  --num-rollout $((EXAMPLES / BATCH)) --rollout-batch-size "$BATCH" --n-samples-per-prompt 1 --global-batch-size "$BATCH" \
  --loss-type sft_loss --calculate-per-token-loss --disable-compute-advantages-and-returns --debug-train-only \
  --tensor-model-parallel-size 1 --pipeline-model-parallel-size 1 --context-parallel-size 1 \
  --expert-model-parallel-size 1 --expert-tensor-parallel-size 1 \
  "${RECOMPUTE_ARGS[@]}" \
  --use-dynamic-batch-size --max-tokens-per-gpu "${MAX_TOKENS_PER_GPU:-16384}" \
  --optimizer adam --lr "$LR" --lr-decay-style constant --weight-decay 0 \
  --adam-beta1 0.9 --adam-beta2 0.999 --adam-eps 1e-8 --clip-grad 1.0 \
  --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32 \
  --attention-softmax-in-fp32 --attention-backend flash --bf16 --seed "${SEED:-42}" --rollout-seed 42 \
  "${SAVE_ARGS[@]}" \
  --use-tensorboard --tb-project-name continual --tb-experiment-name "$RUN_NAME" \
  --use-wandb --wandb-mode offline --disable-wandb-random-suffix --wandb-project slime-continual --wandb-group "$RUN_NAME" \
  ${WANDB_TEAM:+--wandb-team "$WANDB_TEAM"} --wandb-dir "$SLIME_RUN_DIR/tracking" \
  > "$SLIME_RUN_DIR/train-$(date +%Y%m%dT%H%M%S).log" 2>&1

#!/usr/bin/env bash
# ToolBench continual learning on one GPU (usage: toolbench_rounds.sh MODEL MODE LR GPU LANE), evaluated on
# StableToolBench (needs stb_services.sh running).
#   MODEL = base (Qwen3-4B-Base, ToolLLaMA text format) | instruct (Qwen3-4B-Instruct-2507, OpenAI tool calling)
#   MODE = lora (r1) | delta (random 0.05%) | full
# Three rounds G1 -> G2 -> G3 (single tool, intra-category multi-tool, intra-collection multi-tool;
# data/toolbench/round<k>, prepare_toolbench.py: 4000 trajectories x 2 epochs per round), batch 128, constant LR,
# each round from the previous round's merged HF export (new LoRA init SEED 42+k / Delta coordinates DELTA_SEED k),
# as trace_rounds.sh. After every round (and once per MODEL before training, runs/toolbench-<MODEL>-init) stb_eval.sh
# scores FAC on all six solvable test groups: runs/<NAME>/eval/round<k>/fac.json.
set -euo pipefail
MODEL=$1; MODE=$2; LR=$3; GPU=$4; LANE=$5
cd "$(dirname "$0")/../../.."
ROOT=$PWD
case "$MODEL" in
  base) INIT=$ROOT/model/Qwen3-4B-Base; FORMAT=raw; ROLLOUT_FN=scripts.local.continual.raw_sft_rollout.generate_rollout ;;
  instruct) INIT=$ROOT/model/Qwen3-4B-Instruct-2507; FORMAT=chat; ROLLOUT_FN=slime.rollout.sft_rollout.generate_rollout ;;
  *) echo "MODEL must be base or instruct" >&2; exit 2 ;;
esac
BATCH=${BATCH:-128}; ROWS=8000
LORA_RANK=${LORA_RANK:-1}; DENSITY=${DENSITY:-0.0005}
TAG=$MODE; [[ $MODE == lora ]] && TAG=lora-r$LORA_RANK; [[ $MODE == delta ]] && TAG=delta-d$DENSITY
NAME=${NAME:-toolbench-$MODEL-$TAG-lr$LR}
INIT_EVAL=$ROOT/runs/toolbench-$MODEL-init/eval
mkdir -p "$INIT_EVAL"
(
  flock -n 9 || exit 0
  [[ -f $INIT_EVAL/round-1/fac.json ]] || bash scripts/local/continual/stb_eval.sh "$INIT" "$INIT_EVAL/round-1" "$GPU" "$LANE" "$FORMAT"
) 9> "$INIT_EVAL/.lock"
EVAL=$ROOT/runs/$NAME/eval
mkdir -p "$EVAL"; ln -sfn "$INIT_EVAL/round-1" "$EVAL/round-1"
for k in 0 1 2; do
  RUN=$NAME-round$k
  OUT=$ROOT/runs/$RUN/hf
  if [[ ! -f $OUT/config.json ]]; then
    env SFT_DATA=toolbench/round$k TOOL_KEY=tools MAX_TOKENS_PER_GPU=16384 TEST_EVERY_STEPS=${TEST_STEPS:-20} \
      LORA_RANK=$LORA_RANK DENSITY=$DENSITY INIT_DIR="$INIT" SAVE_HF="$OUT" SEED=$((42 + k)) DELTA_SEED=$k \
      RUN_NAME=$RUN ROLLOUT_FN=$ROLLOUT_FN \
      bash scripts/local/continual/sft_round.sh "$MODE" "$BATCH" "$LR" "$GPU" "$LANE" $ROWS
    [[ -f $OUT/config.json ]] || { echo "round $k produced no HF export at $OUT" >&2; exit 1; }
  fi
  [[ -f $EVAL/round$k/fac.json ]] || bash scripts/local/continual/stb_eval.sh "$OUT" "$EVAL/round$k" "$GPU" "$LANE" "$FORMAT"
  INIT=$OUT
done

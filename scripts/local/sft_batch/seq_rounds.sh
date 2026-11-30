#!/usr/bin/env bash
# Continual learning with a fresh adapter per round (usage: seq_rounds.sh MODE LR GPU LANE).
# Defaults are the SimpleQA setting below; DATA_PREFIX (round data dirs), BATCH, ROUND_EXAMPLES, TEST_STEPS,
# LORA_RANK, DENSITY and NAME_PREFIX override it (e.g. DATA_PREFIX=sft-mt-round for the four-task sequence).
# Round k trains only chunk k (data/sft-simpleqa-round<k>, 10 epochs = 10240 rows, batch 128) starting from the
# previous round's merged HF export; LoRA r1 gets a new random init (SEED 42+k), Delta 0.05% a new coordinate set
# (DELTA_SEED k), and the trained adapter is merged into the weights at the end (--save-hf). Test NLL covers all four
# chunks (runs/sft-simpleqa-fresh-<MODE>-lr<LR>-round<k>/test_nll.jsonl; its examples=0 row measures the merge).
set -euo pipefail
MODE=$1; LR=$2; GPU=$3; LANE=$4
cd "$(dirname "$0")/../../.."
ROOT=$PWD
INIT=$ROOT/model/Qwen3-4B-Base
for k in 0 1 2 3; do
    NAME=${NAME_PREFIX:-sft-simpleqa-fresh}-$MODE-lr$LR-round$k
    OUT=$ROOT/runs/$NAME/hf
    env SFT_DATA=${DATA_PREFIX:-sft-simpleqa-round}$k NO_SHUFFLE=1 TEST_EVERY_STEPS=${TEST_STEPS:-8} \
        LORA_RANK=${LORA_RANK:-1} DENSITY=${DENSITY:-0.0005} \
        INIT_DIR="$INIT" SAVE_HF="$OUT" SEED=$((42 + k)) DELTA_SEED=$k RUN_NAME=$NAME \
        bash scripts/local/sft_batch/run_sft.sh "$MODE" "${BATCH:-128}" "$LR" "$GPU" "$LANE" "${ROUND_EXAMPLES:-10240}"
    [[ -f $OUT/config.json ]] || { echo "round $k produced no HF export at $OUT" >&2; exit 1; }
    INIT=$OUT
done

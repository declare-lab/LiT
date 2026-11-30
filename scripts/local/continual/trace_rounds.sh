#!/usr/bin/env bash
# TRACE continual learning on one GPU (usage: trace_rounds.sh MODEL MODE LR GPU LANE).
#   MODEL = base (Qwen3-4B-Base) | instruct (Qwen3-4B-Instruct-2507);  MODE = lora (r1) | delta (random 0.05%) | full
# Eight rounds in the TRACE order (data/trace/round<k>, prepare_trace.py). Round k trains only task k for its official
# number of epochs (batch 128, constant LR, AdamW 0.9/0.999, wd 0, clip 1.0) from the previous round's merged HF
# export, as the SimpleQA sequence (seq_rounds.sh): LoRA gets a new init (SEED 42+k) and Delta a new coordinate set
# (DELTA_SEED k) each round, and the adapter is merged at the end of the round. LORA_RANK / DENSITY override the
# budget (defaults r1 and 0.05%, the same trainable-parameter count).
# After round k, generate.py answers the test sets of tasks 0..k (TRACE sampling: T=0.1, <=512 new tokens) into
# runs/<NAME>/eval/round<k>/ and score_trace.py updates runs/<NAME>/eval/scores.json (R matrix, OP, BWT).
# Format: instruct trains and answers in its chat template; base in the raw TRACE text format (prompt + answer +
# <|endoftext|>, raw_sft_rollout.py), because Qwen3-4B-Base's chat tokens are untrained (see that file); its runs are
# named trace-base-raw-*.
# The model before training is evaluated once per MODEL in runs/trace-<MODEL>[-raw]-init/eval/round-1 (all 8 tasks).
# A finished round (HF export + predictions) is skipped, so a stopped sequence resumes at the first missing round.
# FIXED=1 keeps one set of trainable parameters for all eight tasks instead (runs named trace-<model>-<tag>-fixed-*):
# Delta trains the same coordinates every round (DELTA_SEED 0; the round still starts from the previous merged export),
# LoRA trains one adapter throughout (round k>0 loads round k-1's Megatron checkpoint, base = the original model and
# the adapter so far, via sft_round.sh LOAD_DIR). Both start every round with a fresh optimizer, as the default runs.
set -euo pipefail
MODEL=$1; MODE=$2; LR=$3; GPU=$4; LANE=$5
cd "$(dirname "$0")/../../.."
ROOT=$PWD
case "$MODEL" in
  base) INIT=$ROOT/model/Qwen3-4B-Base; FMT=-raw; RAW=1; ROLLOUT_FN=scripts.local.continual.raw_sft_rollout.generate_rollout ;;
  instruct) INIT=$ROOT/model/Qwen3-4B-Instruct-2507; FMT=; RAW=0; ROLLOUT_FN=slime.rollout.sft_rollout.generate_rollout ;;
  qwen3-8b-base) INIT=$ROOT/model/Qwen3-8B-Base; FMT=-raw; RAW=1
    export MODEL_CFG=qwen3-8B
    ROLLOUT_FN=scripts.local.continual.raw_sft_rollout.generate_rollout ;;
  qwen3.5-9b-base) INIT=$ROOT/model/Qwen3.5-9B-Base; FMT=-raw; RAW=1
    export MODEL_CFG=qwen3.5-9B
    ROLLOUT_FN=scripts.local.continual.raw_sft_rollout.generate_rollout ;;
  *) echo "Unknown TRACE model: $MODEL" >&2; exit 2 ;;
esac
TRACE_DATA=${TRACE_DATA:-trace}
TASKS=(C-STANCE FOMC MeetingBank Py150 ScienceQA NumGLUE-cm NumGLUE-ds 20Minuten)
EPOCHS=(5 3 7 5 3 5 5 7)
BATCH=${BATCH:-128}
LORA_RANK=${LORA_RANK:-1}; DENSITY=${DENSITY:-0.0005}
TAG=$MODE; [[ $MODE == lora ]] && TAG=lora-r$LORA_RANK; [[ $MODE == delta ]] && TAG=delta-d$DENSITY
FIXED=${FIXED:-0}; [[ $FIXED == 1 ]] && TAG=$TAG-fixed
NAME=${NAME:-trace-$MODEL$FMT-$TAG-lr$LR}
BASE_MODEL=$INIT
SCORE_PY=${SCORE_PY:-"$ROOT/.venv/bin/python"}
export CUDA_VISIBLE_DEVICES=$GPU
# Same runtime environment as run_sft.sh (SGLang's Triton kernels need the driver's libcuda).
export CUDA_HOME=/usr/local/cuda-12.9 TRITON_LIBCUDA_PATH=/usr/local/nvidia/lib64 TOKENIZERS_PARALLELISM=false
gen() { # model_dir out_dir task...
  local model=$1 out=$2; shift 2
  local files=(); for t in "$@"; do files+=("$ROOT/data/$TRACE_DATA/$t/test.jsonl"); done
  mkdir -p "$out"
  RAW=$RAW SGLANG_PORT=$((31000 + LANE * 50)) PYTHONPATH=$ROOT "$ROOT/.venv/bin/python" scripts/local/continual/generate.py "$model" "$out" "${files[@]}" \
    >> "$out/generate.log" 2>&1
}
INIT_EVAL=$ROOT/runs/trace-$MODEL$FMT-init/eval
# One sequence per MODEL evaluates the initial model (the lock holder); the others go straight to training.
mkdir -p "$INIT_EVAL"
(
  flock -n 9 || exit 0
  if [[ ! -f $INIT_EVAL/round-1/20Minuten.jsonl ]]; then
    gen "$INIT" "$INIT_EVAL/round-1" "${TASKS[@]}"
    "$SCORE_PY" scripts/local/continual/score_trace.py "$INIT_EVAL" > /dev/null
  fi
) 9> "$INIT_EVAL/.lock"
EVAL=$ROOT/runs/$NAME/eval
mkdir -p "$EVAL"; ln -sfn "$INIT_EVAL/round-1" "$EVAL/round-1"
for k in 0 1 2 3 4 5 6 7; do
  RUN=$NAME-round$k
  OUT=$ROOT/runs/$RUN/hf
  if [[ ! -f $OUT/config.json ]]; then
    DSEED=$k; LOAD=; ROUND_INIT=$INIT
    if [[ $FIXED == 1 ]]; then
      DSEED=0
      [[ $MODE == lora && $k -gt 0 ]] && { ROUND_INIT=$BASE_MODEL; LOAD=$ROOT/runs/$NAME-round$((k - 1))/hf.megatron; }
    fi
    env SFT_DATA=$TRACE_DATA/round$k TEST_EVERY_STEPS=${TEST_STEPS:-50} LORA_RANK=$LORA_RANK DENSITY=$DENSITY \
      INIT_DIR="$ROUND_INIT" LOAD_DIR="$LOAD" SAVE_HF="$OUT" SEED=$((42 + k)) DELTA_SEED=$DSEED RUN_NAME=$RUN ROLLOUT_FN=$ROLLOUT_FN \
      bash scripts/local/continual/sft_round.sh "$MODE" "$BATCH" "$LR" "$GPU" "$LANE" $((5000 * EPOCHS[k]))
    [[ -f $OUT/config.json ]] || { echo "round $k produced no HF export at $OUT" >&2; exit 1; }
  fi
  gen "$OUT" "$EVAL/round$k" "${TASKS[@]:0:$((k + 1))}"
  "$SCORE_PY" scripts/local/continual/score_trace.py "$EVAL"
  INIT=$OUT
done

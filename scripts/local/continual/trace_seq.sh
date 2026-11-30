#!/usr/bin/env bash
# TRACE continual learning on one GPU (usage: trace_seq.sh MODEL MODE LR GPU LANE).
#   MODEL = base (Qwen3-4B-Base) | instruct (Qwen3-4B-Instruct-2507);  MODE = lora (r1) | delta (random 0.05%) | full
# Eight rounds in the TRACE order (data/trace/round<k>, prepare_trace.py). Round k trains only task k for its official
# number of epochs (batch 128, constant LR, AdamW 0.9/0.999, wd 0, clip 1.0) from the previous round's merged HF
# export, as the SimpleQA sequence (seq_rounds.sh): LoRA gets a new init (SEED 42+k) and Delta a new coordinate set
# (DELTA_SEED k) each round, and the adapter is merged at the end of the round. LORA_RANK / DENSITY override the
# budget (defaults r1 and 0.05%, the same trainable-parameter count).
# After round k, generate.py answers the test sets of tasks 0..k (TRACE sampling: T=0.1, <=512 new tokens) into
# runs/<NAME>/eval/round<k>/ and score_trace.py updates runs/<NAME>/eval/scores.json (R matrix, OP, BWT).
# The model before training is evaluated once per MODEL in runs/trace-<MODEL>-init/eval/round-1 (all 8 tasks).
# A finished round (HF export + predictions) is skipped, so a stopped sequence resumes at the first missing round.
set -euo pipefail
MODEL=$1; MODE=$2; LR=$3; GPU=$4; LANE=$5
cd "$(dirname "$0")/../../.."
ROOT=$PWD
case "$MODEL" in
  base) INIT=$ROOT/model/Qwen3-4B-Base ;;
  instruct) INIT=$ROOT/model/Qwen3-4B-Instruct-2507 ;;
  *) echo "MODEL must be base or instruct" >&2; exit 2 ;;
esac
TASKS=(C-STANCE FOMC MeetingBank Py150 ScienceQA NumGLUE-cm NumGLUE-ds 20Minuten)
EPOCHS=(5 3 7 5 3 5 5 7)
BATCH=${BATCH:-128}
LORA_RANK=${LORA_RANK:-1}; DENSITY=${DENSITY:-0.0005}
TAG=$MODE; [[ $MODE == lora ]] && TAG=lora-r$LORA_RANK; [[ $MODE == delta ]] && TAG=delta-d$DENSITY
NAME=${NAME:-trace-$MODEL-$TAG-lr$LR}
SCORE_PY=${SCORE_PY:-"$ROOT/.venv/bin/python"}
export CUDA_VISIBLE_DEVICES=$GPU
# Same runtime environment as run_sft.sh (SGLang's Triton kernels need the driver's libcuda).
export CUDA_HOME=/usr/local/cuda-12.9 TRITON_LIBCUDA_PATH=/usr/local/nvidia/lib64 TOKENIZERS_PARALLELISM=false
gen() { # model_dir out_dir task...
  local model=$1 out=$2; shift 2
  local files=(); for t in "$@"; do files+=("$ROOT/data/trace/$t/test.jsonl"); done
  mkdir -p "$out"
  SGLANG_PORT=$((31000 + LANE * 50)) PYTHONPATH=$ROOT "$ROOT/.venv/bin/python" scripts/local/continual/generate.py "$model" "$out" "${files[@]}" \
    >> "$out/generate.log" 2>&1
}
INIT_EVAL=$ROOT/runs/trace-$MODEL-init/eval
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
    env SFT_DATA=trace/round$k NO_SHUFFLE=1 TEST_EVERY_STEPS=${TEST_STEPS:-50} LORA_RANK=$LORA_RANK DENSITY=$DENSITY \
      INIT_DIR="$INIT" SAVE_HF="$OUT" SEED=$((42 + k)) DELTA_SEED=$k RUN_NAME=$RUN \
      bash scripts/local/sft_batch/run_sft.sh "$MODE" "$BATCH" "$LR" "$GPU" "$LANE" $((5000 * EPOCHS[k]))
    [[ -f $OUT/config.json ]] || { echo "round $k produced no HF export at $OUT" >&2; exit 1; }
  fi
  gen "$OUT" "$EVAL/round$k" "${TASKS[@]:0:$((k + 1))}"
  "$SCORE_PY" scripts/local/continual/score_trace.py "$EVAL"
  INIT=$OUT
done

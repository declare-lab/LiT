#!/usr/bin/env bash
# Evaluate MMLU now on the given GPUs, alongside running training (one run per GPU, workers pull round-robin
# from the list; SGLang KV fraction 0.35 so a co-resident training job keeps its memory).
# Usage: eval_mmlu_now.sh GPU[,GPU...]   (list = bases + runs with a step-100 checkpoint)
S="$(cd "$(dirname "$0")" && pwd)"
cd "$S/../../.."
export SGLANG_MEM_FRACTION=${SGLANG_MEM_FRACTION:-0.35}
IFS=, read -ra GPUS <<< "$1"; N=${#GPUS[@]}
LIST=$(mktemp); { echo base-bf16; echo base-fp8
  for d in runs/qwen3-4b-base-*/checkpoints; do
    [[ "$(cat $d/latest_checkpointed_iteration.txt 2>/dev/null)" == 99 ]] && basename "$(dirname $d)"; done; } > $LIST
echo "MMLU: $(wc -l < $LIST) models on GPUs ${GPUS[*]}"; cat $LIST
worker() { local k=$1 gpu=${GPUS[$1]} i=0
  sleep $((k * 180))  # stagger: Ray workers hang during start when several local clusters boot at once
  while read -r run; do
    if (( i % N == k )) && [[ ! -f runs/eval-mmlu-$run/eval_results.md ]]; then
      echo "$(date +%T) GPU $gpu: $run"; bash $S/eval_mmlu.sh $gpu $((8 + gpu)) $run || echo "$(date +%T) GPU $gpu FAILED: $run"
    fi; i=$((i + 1))
  done < $LIST; }
for k in "${!GPUS[@]}"; do worker $k & done; wait
echo "MMLU done"

#!/usr/bin/env bash
# After every training job on the node has finished, evaluate MMLU for all finished runs on 8 GPUs (one run per GPU,
# eight workers pulling from the list). Usage: eval_mmlu_queue.sh   (list = bases + runs with a step-100 checkpoint)
S="$(cd "$(dirname "$0")" && pwd)"
cd "$S/../../.."
while pgrep -f "^python train.py" >/dev/null || pgrep -f "fp8_study/(delta_layers|lora_1gpu|delta_mlp_only)" >/dev/null \
  || pgrep -f "fp8_run(_nowait)?\.sh" >/dev/null; do sleep 300; done
LIST=$(mktemp); { echo base-bf16; echo base-fp8
  for d in runs/qwen3-4b-base-*/checkpoints; do
    [[ "$(cat $d/latest_checkpointed_iteration.txt 2>/dev/null)" == 99 ]] && basename "$(dirname $d)"; done; } > $LIST
echo "MMLU queue: $(wc -l < $LIST) models"
worker() { local gpu=$1 i=0
  while read -r run; do
    if (( i % 8 == gpu )) && [[ ! -f runs/eval-mmlu-$run/eval_results.md ]]; then
      echo "$(date +%T) GPU $gpu: $run"; bash $S/eval_mmlu.sh $gpu $((8 + gpu)) $run || echo "$(date +%T) GPU $gpu FAILED: $run"
    fi; i=$((i + 1))
  done < $LIST; }
for g in 0 1 2 3 4 5 6 7; do worker $g & done; wait
echo "MMLU queue done"

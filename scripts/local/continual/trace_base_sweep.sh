#!/usr/bin/env bash
# TRACE sweep for Qwen3-4B-Base in the raw text format (trace_rounds.sh), on the GPUs left free by the Instruct
# sweep (trace_sweep.sh, whose Base sequences used the chat template and are superseded). Same LR grids.
cd "$(dirname "$0")/../../.."
mkdir -p runs/trace-sweep
declare -A LANES=(
  [0]="delta 1e-2;lora 1e-3"
  [2]="delta 3e-3;lora 3e-4"
  [3]="delta 3e-2"
  [4]="lora 1e-4"
)
for gpu in 0 2 3 4; do
  (
    IFS=';' read -ra jobs <<< "${LANES[$gpu]}"
    for job in "${jobs[@]}"; do
      read -r mode lr <<< "$job"
      echo "$(date '+%F %T') start base-raw $mode $lr"
      bash scripts/local/continual/trace_rounds.sh base "$mode" "$lr" "$gpu" "$((gpu + 16))"; rc=$?
      echo "$(date '+%F %T') end base-raw $mode $lr rc=$rc"
    done
  ) >> "runs/trace-sweep/base-gpu$gpu.log" 2>&1 &
  sleep 20
done
wait

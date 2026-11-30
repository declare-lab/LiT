#!/usr/bin/env bash
# TRACE learning-rate sweep, Qwen3-4B-Base and Qwen3-4B-Instruct-2507, LoRA r1 vs Delta 0.05% (same parameter
# count): one sequence per GPU, each GPU running its list in order. LoRA LR 1e-4 / 3e-4 / 1e-3 (TRACE's LoRA used
# 1e-4; SimpleQA r1 best 3e-4), Delta LR 3e-3 / 1e-2 / 3e-2 (SimpleQA 0.05% best 1e-2).
# Logs: runs/trace-sweep/gpu<N>.log; per sequence see trace_seq.sh.
cd "$(dirname "$0")/../../.."
mkdir -p runs/trace-sweep
LANES=(
  "base delta 1e-2;base lora 1e-3"
  "base delta 3e-3;instruct lora 1e-3"
  "base delta 3e-2"
  "base lora 3e-4"
  "base lora 1e-4"
  "instruct delta 1e-2"
  "instruct delta 3e-3;instruct delta 3e-2"
  "instruct lora 3e-4;instruct lora 1e-4"
)
for gpu in 0 1 2 3 4 5 6 7; do
  (
    IFS=';' read -ra jobs <<< "${LANES[$gpu]}"
    for job in "${jobs[@]}"; do
      read -r model mode lr <<< "$job"
      echo "$(date '+%F %T') start $model $mode $lr"
      bash scripts/local/continual/trace_seq.sh "$model" "$mode" "$lr" "$gpu" "$((gpu + 8))"; rc=$?
      echo "$(date '+%F %T') end $model $mode $lr rc=$rc"
    done
  ) >> "runs/trace-sweep/gpu$gpu.log" 2>&1 &
  sleep 20
done
wait

#!/usr/bin/env bash
# Greedy evaluation (eval_greedy.sh) of the 7B and 8B Delta / LoRA r1 step-100 checkpoints, one GPU per lane, runs in
# sequence on each lane (GPUs 2 and 3). An evaluation that ends without eval_results.md is retried once.
# Log: runs/greedy-queue.log
cd "$(dirname "$0")/../../.."
LOG=runs/greedy-queue.log
log() { echo "$(date +%m-%d\ %H:%M:%S) $*" >> $LOG; }
ev() {  # GPU LANE RUN
  for t in 1 2; do
    bash scripts/local/math_eval/eval_greedy.sh $1 $2 $3; local rc=$?
    log "eval gpu$1 $3 rc=$rc try$t"
    [[ -f runs/eval-greedy-$3/eval_results.md ]] && return
    [[ $t == 1 ]] && mv runs/eval-greedy-$3 runs/eval-greedy-$3-failed-$(date +%H%M%S)
  done
}
lane() { local g=$1 ln=$2; shift 2; for r in "$@"; do ev $g $ln $r; done; }
log "queue start"
lane 2 60 scale-qwen2.5-math-7b-delta-0.05-dapo scale-qwen2.5-math-7b-lora-r1-dapo scale-qwen3-8b-delta-0.05-grpo scale-qwen3-8b-delta-0.05-dapo &
lane 3 61 scale-qwen2.5-math-7b-delta-0.05-grpo scale-qwen2.5-math-7b-lora-r1-grpo scale-qwen3-8b-lora-r1-grpo scale-qwen3-8b-lora-r1-dapo &
wait
log "ALL DONE"

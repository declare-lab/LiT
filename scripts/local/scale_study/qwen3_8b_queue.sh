#!/usr/bin/env bash
# Qwen3-8B-Base scale study (4B settings, 16k responses): {delta-0.05, lora-r1, logra-r1} x {grpo, dapo}.
# Lane A (GPUs 0-3) trains the three GRPO runs, lane B (GPUs 4-7) the three DAPO runs; when a lane finishes, it
# runs the math-4 evaluation (scripts/local/math_eval/eval_ckpt.sh) of its runs on its GPUs, one GPU per run
# (lane A also evaluates the base model). An evaluation that ends without eval_results.md is retried once.
# Log: runs/qwen3-8b-queue.log
cd "$(dirname "$0")/../../.."
LOG=runs/qwen3-8b-queue.log
log() { echo "$(date +%m-%d\ %H:%M:%S) $*" >> $LOG; }
ev() {  # GPU LANE RUN
  for t in 1 2; do
    bash scripts/local/math_eval/eval_ckpt.sh $1 $2 $3; local rc=$?
    log "eval gpu$1 $3 rc=$rc try$t"
    [[ -f runs/eval-math4-$3/eval_results.md ]] && return
    [[ $t == 1 ]] && mv runs/eval-math4-$3 runs/eval-math4-$3-failed-$(date +%H%M%S)
  done
}
lane() {  # GPUS LANE ALGO EVAL_GPUS... ; trains the three methods, then evaluates them
  local gpus=$1 ln=$2 algo=$3; shift 3
  for m in delta-0.05 lora-r1 logra-r1; do
    log "train start $m-$algo gpus $gpus"
    bash scripts/local/scale_study/run.sh $gpus $ln qwen3-8b $m $algo
    log "train end $m-$algo rc=$? ckpt=$(ls -d runs/scale-qwen3-8b-$m-$algo/checkpoints/iter_0000099 2>/dev/null)"
  done
  local runs=(scale-qwen3-8b-delta-0.05-$algo scale-qwen3-8b-lora-r1-$algo scale-qwen3-8b-logra-r1-$algo)
  [[ $algo == grpo ]] && runs+=(base-qwen3-8b)
  for r in "${runs[@]}"; do g=$1; shift; ev $g $((50 + g)) $r & done
  wait
}
log "queue start"
lane 0,1,2,3 20 grpo 0 1 2 3 &
lane 4,5,6,7 21 dapo 4 5 6 &
wait
log "ALL DONE"

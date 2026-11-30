#!/usr/bin/env bash
# Rerun math-4 for the cs1 r1/r16 pairs: the queues used eval lanes 88-91, whose SGLang gRPC port (15000 + 500 lane + 10000)
# exceeds 65535. Lanes 60/61 here. Log: runs/math4-rerun-cs1.log
cd "$(dirname "$0")/../../.."
LOG=runs/math4-rerun-cs1.log
log() { echo "$(date +%m-%d\ %H:%M:%S) $*" >> $LOG; }
lane() {  # GPUS LANE METHOD...
  local g=$1 l=$2; shift 2
  for m in "$@"; do n=scale-qwen3-4b-$m-grpo-a1000-cs1-klseq-kb; log "math4 start $n gpus $g"
    bash scripts/local/math_eval/eval_ckpt.sh $g $l $n; log "math4 end $n rc=$?"; done
}
lane 4,5,6,7 60 delta-r1match delta-r16match &
lane 0,1,2,3 61 lora-r1 lora-r16 &
wait; log "ALL DONE"

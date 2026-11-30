#!/usr/bin/env bash
# As pair_cs1_queue.sh but with the KL budgeted per token (run.sh default; no KL_UNIT=sequence): b0 rule, budget 1x,
# alpha cap 1000, non-deterministic inference, seed cs1. Delta with LoRA r1's trainable count (GPUs 4-7) and LoRA r1
# (GPUs 0-3); each then runs math-4 (T=1) on its own 4 GPUs (eval lanes 60/61: the gRPC port must stay below 65536).
# Log: runs/pair-cs1-tok-queue.log
cd "$(dirname "$0")/../../.."
LOG=runs/pair-cs1-tok-queue.log
log() { echo "$(date +%m-%d\ %H:%M:%S) $*" >> $LOG; }
one() {  # GPUS LANE METHOD EVAL_LANE
  local name=scale-qwen3-4b-$3-grpo-a1000-cs1-kb
  log "train start $name gpus $1"
  ALPHA_MAX=1000 CSEED=1 KL_BIAS=1 bash scripts/local/scale_study/run.sh $1 $2 qwen3-4b $3 grpo
  log "train end $name rc=$? ckpt=$(ls -d runs/$name/checkpoints/iter_0000099 2>/dev/null)"
  [[ -d runs/$name/checkpoints/iter_0000099 ]] || return
  bash scripts/local/math_eval/eval_ckpt.sh $1 $4 $name
  log "math4 end $name rc=$?"
}
one 4,5,6,7 28 delta-r1match 60 &
one 0,1,2,3 29 lora-r1 61 &
wait
log "ALL DONE"

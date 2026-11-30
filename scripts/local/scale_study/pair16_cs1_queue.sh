#!/usr/bin/env bash
# Same settings as pair_cs1_queue.sh (b0 rule, budget 1x, alpha cap 1000, KL per response, non-deterministic, seed
# cs1) at LoRA r16's trainable count: Delta 0.909% (delta-r16match, GPUs 4-7) and LoRA r16 (GPUs 0-3). Each lane starts
# after the r1 pair's run on the same GPUs has finished training and math-4; then math-4 on its own GPUs.
# Log: runs/pair16-cs1-queue.log
cd "$(dirname "$0")/../../.."
LOG=runs/pair16-cs1-queue.log
log() { echo "$(date +%m-%d\ %H:%M:%S) $*" >> $LOG; }
one() {  # GPUS LANE METHOD EVAL_LANE PREV_METHOD
  until grep -q "math4 end scale-qwen3-4b-$5-grpo-a1000-cs1-klseq-kb" runs/pair-cs1-queue.log; do sleep 60; done
  local name=scale-qwen3-4b-$3-grpo-a1000-cs1-klseq-kb
  log "train start $name gpus $1"
  ALPHA_MAX=1000 CSEED=1 KL_UNIT=sequence KL_BIAS=1 bash scripts/local/scale_study/run.sh $1 $2 qwen3-4b $3 grpo
  log "train end $name rc=$? ckpt=$(ls -d runs/$name/checkpoints/iter_0000099 2>/dev/null)"
  [[ -d runs/$name/checkpoints/iter_0000099 ]] || return
  bash scripts/local/math_eval/eval_ckpt.sh $1 $4 $name
  log "math4 end $name rc=$?"
}
one 4,5,6,7 30 delta-r16match 90 delta-r1match &
one 0,1,2,3 31 lora-r16 91 lora-r1 &
wait
log "ALL DONE"

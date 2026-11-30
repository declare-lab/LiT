#!/usr/bin/env bash
# Fixed lr 3e-4, no KL step control, Qwen3-4B GRPO, seed cs1, adapter execution, 100 steps: Delta 0.909% (GPUs 4-7)
# and LoRA r16 (GPUs 0-3). Each lane starts after the lr 1e-4 run on the same GPUs has finished training and math-4
# (or ended without a checkpoint); then math-4 (T=1) on its own GPUs (eval lanes 68/69).
# Log: runs/fixedlr-r16-pair-3e-4-queue.log
cd "$(dirname "$0")/../../.."
LOG=runs/fixedlr-r16-pair-3e-4-queue.log
PREV=runs/fixedlr-r16-pair-1e-4-queue.log
log() { echo "$(date +%m-%d\ %H:%M:%S) $*" >> $LOG; }
one() {  # GPUS LANE METHOD EVAL_LANE
  local prev=scale-qwen3-4b-$3-grpo-cs1-nokl-lr1e-4 name=scale-qwen3-4b-$3-grpo-cs1-nokl-lr3e-4
  until grep -q "math4 end $prev" $PREV || { grep -q "train end $prev" $PREV && [[ ! -d runs/$prev/checkpoints/iter_0000099 ]]; }; do sleep 60; done
  log "train start $name gpus $1"
  NOKL=1 LR_SET=3e-4 CSEED=1 bash scripts/local/scale_study/run.sh $1 $2 qwen3-4b $3 grpo
  log "train end $name rc=$? ckpt=$(ls -d runs/$name/checkpoints/iter_0000099 2>/dev/null)"
  [[ -d runs/$name/checkpoints/iter_0000099 ]] || return
  bash scripts/local/math_eval/eval_ckpt.sh $1 $4 $name
  log "math4 end $name rc=$?"
}
one 4,5,6,7 37 delta-r16match 68 &
one 0,1,2,3 38 lora-r16 69 &
wait
log "ALL DONE"

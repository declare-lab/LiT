#!/usr/bin/env bash
# Qwen3-8B-Base, fixed lr 2e-4, no KL step control, GRPO, seed cs1, adapter execution, 100 steps: Delta matched to
# LoRA r16 (0.628%, GPUs 4-7, starts now) and LoRA r16 (GPUs 0-3, after the 4B lr 3e-4 queue has ended); then math-4
# (T=1) on the same GPUs (eval lanes 70/71). Log: runs/fixedlr-8b-r16-pair-queue.log
cd "$(dirname "$0")/../../.."
LOG=runs/fixedlr-8b-r16-pair-queue.log
PREV=runs/fixedlr-r16-pair-3e-4-queue.log
log() { echo "$(date +%m-%d\ %H:%M:%S) $*" >> $LOG; }
one() {  # GPUS LANE METHOD EVAL_LANE WAIT
  local name=scale-qwen3-8b-$3-grpo-cs1-nokl-lr2e-4
  [[ $5 == 1 ]] && until grep -q "ALL DONE" $PREV; do sleep 60; done
  log "train start $name gpus $1"
  NOKL=1 LR_SET=2e-4 CSEED=1 bash scripts/local/scale_study/run.sh $1 $2 qwen3-8b $3 grpo
  log "train end $name rc=$? ckpt=$(ls -d runs/$name/checkpoints/iter_0000099 2>/dev/null)"
  [[ -d runs/$name/checkpoints/iter_0000099 ]] || return
  bash scripts/local/math_eval/eval_ckpt.sh $1 $4 $name
  log "math4 end $name rc=$?"
}
one 4,5,6,7 39 delta-r16match 70 0 &
one 0,1,2,3 40 lora-r16 71 1 &
wait
log "ALL DONE"

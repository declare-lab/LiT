#!/usr/bin/env bash
# Fixed learning rate, no KL step control (NOKL=1), Qwen3-4B GRPO, seed cs1, adapter execution, 100 steps:
# Delta 0.909% (LoRA r16's trainable count) at lr 2e-4 on GPUs 4-7 and LoRA r16 at lr 2e-5 on GPUs 0-3.
# Each then runs math-4 (T=1) on its own 4 GPUs (eval lanes 63/64). Log: runs/fixedlr-r16-pair-queue.log
cd "$(dirname "$0")/../../.."
LOG=runs/fixedlr-r16-pair-queue.log
log() { echo "$(date +%m-%d\ %H:%M:%S) $*" >> $LOG; }
one() {  # GPUS LANE METHOD LR EVAL_LANE
  local name=scale-qwen3-4b-$3-grpo-cs1-nokl-lr$4
  log "train start $name gpus $1"
  NOKL=1 LR_SET=$4 CSEED=1 bash scripts/local/scale_study/run.sh $1 $2 qwen3-4b $3 grpo
  log "train end $name rc=$? ckpt=$(ls -d runs/$name/checkpoints/iter_0000099 2>/dev/null)"
  [[ -d runs/$name/checkpoints/iter_0000099 ]] || return
  bash scripts/local/math_eval/eval_ckpt.sh $1 $5 $name
  log "math4 end $name rc=$?"
}
one 4,5,6,7 32 delta-r16match 2e-4 63 &
one 0,1,2,3 33 lora-r16 2e-5 64 &
wait
log "ALL DONE"

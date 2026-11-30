#!/usr/bin/env bash
# Qwen3-4B GRPO pair with identical randomness: Delta (LoRA r1's trainable count, coordinate seed 2) on GPUs 4-7 and
# LoRA r1 (A initialisation seed 2) on GPUs 0-3, both with the KL budgeted per response and SGLang deterministic
# inference; each then runs the math-4 evaluation (T=1) on its own 4 GPUs. run.sh waits for idle GPUs.
# Log: runs/det-pair-queue.log
cd "$(dirname "$0")/../../.."
LOG=runs/det-pair-queue.log
log() { echo "$(date +%m-%d\ %H:%M:%S) $*" >> $LOG; }
one() {  # GPUS LANE METHOD EVAL_LANE
  local name=scale-qwen3-4b-$3-grpo-cs2-klseq-det
  log "train start $name gpus $1"
  CSEED=2 KL_UNIT=sequence DET=1 bash scripts/local/scale_study/run.sh $1 $2 qwen3-4b $3 grpo
  log "train end $name rc=$? ckpt=$(ls -d runs/$name/checkpoints/iter_0000099 2>/dev/null)"
  [[ -d runs/$name/checkpoints/iter_0000099 ]] || return
  bash scripts/local/math_eval/eval_ckpt.sh $1 $4 $name
  log "math4 end $name rc=$?"
}
one 4,5,6,7 24 delta-r1match 84 &
one 0,1,2,3 25 lora-r1 85 &
wait
log "ALL DONE"

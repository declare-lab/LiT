#!/usr/bin/env bash
# Qwen3-4B GRPO pair under the b0 rule (run.sh default KL_BIAS=1), budget 1x (3e-4 -> 3e-5), alpha cap 1000, KL per
# response, SGLang deterministic inference, seed cs1 for both: Delta with LoRA r1's trainable count (coordinate seed 1,
# GPUs 4-7) and LoRA r1 (A seed 1, GPUs 0-3); each then runs math-4 (T=1) on its own 4 GPUs.
# Log: runs/det-pair-cs1-queue.log
cd "$(dirname "$0")/../../.."
LOG=runs/det-pair-cs1-queue.log
log() { echo "$(date +%m-%d\ %H:%M:%S) $*" >> $LOG; }
one() {  # GPUS LANE METHOD EVAL_LANE
  local name=scale-qwen3-4b-$3-grpo-a1000-cs1-klseq-det-kb
  log "train start $name gpus $1"
  ALPHA_MAX=1000 CSEED=1 KL_UNIT=sequence DET=1 KL_BIAS=1 bash scripts/local/scale_study/run.sh $1 $2 qwen3-4b $3 grpo
  log "train end $name rc=$? ckpt=$(ls -d runs/$name/checkpoints/iter_0000099 2>/dev/null)"
  [[ -d runs/$name/checkpoints/iter_0000099 ]] || return
  bash scripts/local/math_eval/eval_ckpt.sh $1 $4 $name
  log "math4 end $name rc=$?"
}
one 4,5,6,7 28 delta-r1match 88 &
one 0,1,2,3 29 lora-r1 89 &
wait
log "ALL DONE"

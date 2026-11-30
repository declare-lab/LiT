#!/usr/bin/env bash
# Qwen3-4B GRPO pair as det_pair_queue.sh (Delta with LoRA r1's trainable count, coordinate seed 2, GPUs 4-7; LoRA r1,
# A seed 2, GPUs 0-3; KL per response; SGLang deterministic inference) with the KL budget x3 (9e-4 -> 9e-5), alpha cap
# 1000 and the b0 rule (--delta-rl-kl-real-bias); each then runs math-4 (T=1) on its own 4 GPUs.
# Log: runs/det-pair-b3x-queue.log
cd "$(dirname "$0")/../../.."
LOG=runs/det-pair-b3x-queue.log
log() { echo "$(date +%m-%d\ %H:%M:%S) $*" >> $LOG; }
one() {  # GPUS LANE METHOD EVAL_LANE
  local name=scale-qwen3-4b-$3-grpo-a1000-cs2-klseq-det-b3x-kb
  log "train start $name gpus $1"
  ALPHA_MAX=1000 CSEED=2 KL_UNIT=sequence DET=1 KL_BUDGET_X=3 KL_BIAS=1 bash scripts/local/scale_study/run.sh $1 $2 qwen3-4b $3 grpo
  log "train end $name rc=$? ckpt=$(ls -d runs/$name/checkpoints/iter_0000099 2>/dev/null)"
  [[ -d runs/$name/checkpoints/iter_0000099 ]] || return
  bash scripts/local/math_eval/eval_ckpt.sh $1 $4 $name
  log "math4 end $name rc=$?"
}
one 4,5,6,7 24 delta-r1match 84 &
one 0,1,2,3 25 lora-r1 85 &
wait
log "ALL DONE"

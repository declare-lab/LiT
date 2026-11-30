#!/usr/bin/env bash
# After the x3-budget deterministic Delta/LoRA pair (runs/det-pair-b3x-queue.log "ALL DONE"): Qwen3-4B LoRA r1 GRPO
# with A initialisation seeds 0 (GPUs 0-3) and 1 (GPUs 4-7), the pair's settings (KL per response, deterministic
# inference, budget x3, alpha cap 1000, b0 rule), each followed by the math-4 evaluation (T=1) on its own 4 GPUs. Log: runs/lora-seed-queue.log
cd "$(dirname "$0")/../../.."
LOG=runs/lora-seed-queue.log
log() { echo "$(date +%m-%d\ %H:%M:%S) $*" >> $LOG; }
log "waiting for the x3-budget det pair"
until grep -q "ALL DONE" runs/det-pair-b3x-queue.log 2>/dev/null; do sleep 60; done
one() {  # GPUS LANE SEED EVAL_LANE
  local name=scale-qwen3-4b-lora-r1-grpo-a1000-cs$3-klseq-det-b3x-kb
  log "train start $name gpus $1"
  ALPHA_MAX=1000 CSEED=$3 KL_UNIT=sequence DET=1 KL_BUDGET_X=3 KL_BIAS=1 bash scripts/local/scale_study/run.sh $1 $2 qwen3-4b lora-r1 grpo
  log "train end $name rc=$? ckpt=$(ls -d runs/$name/checkpoints/iter_0000099 2>/dev/null)"
  [[ -d runs/$name/checkpoints/iter_0000099 ]] || return
  bash scripts/local/math_eval/eval_ckpt.sh $1 $4 $name
  log "math4 end $name rc=$?"
}
one 0,1,2,3 26 0 86 &
one 4,5,6,7 27 1 87 &
wait
log "ALL DONE"

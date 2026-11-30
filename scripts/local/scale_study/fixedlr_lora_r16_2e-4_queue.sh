#!/usr/bin/env bash
# LoRA r16 at a fixed lr 2e-4, no KL step control, seed cs1 (the counterpart of delta-r16match at 2e-4 in
# fixedlr_r16_pair_queue.sh; replaces that queue's LoRA lr 2e-5 lane, stopped at step 5). GPUs 0-3, then math-4
# (eval lane 65). Log: runs/fixedlr-r16-pair-queue.log
cd "$(dirname "$0")/../../.."
LOG=runs/fixedlr-r16-pair-queue.log
log() { echo "$(date +%m-%d\ %H:%M:%S) $*" >> $LOG; }
name=scale-qwen3-4b-lora-r16-grpo-cs1-nokl-lr2e-4
log "train start $name gpus 0,1,2,3"
NOKL=1 LR_SET=2e-4 CSEED=1 bash scripts/local/scale_study/run.sh 0,1,2,3 34 qwen3-4b lora-r16 grpo
log "train end $name rc=$? ckpt=$(ls -d runs/$name/checkpoints/iter_0000099 2>/dev/null)"
[[ -d runs/$name/checkpoints/iter_0000099 ]] || exit
bash scripts/local/math_eval/eval_ckpt.sh 0,1,2,3 65 $name
log "math4 end $name rc=$?"

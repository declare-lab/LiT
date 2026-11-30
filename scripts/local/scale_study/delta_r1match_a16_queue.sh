#!/usr/bin/env bash
# Delta with LoRA r1's trainable count, alpha cap 16 (0.9% trains best near lr 1e-4; 16x fewer coordinates -> about
# lr 1.6e-3 = alpha 16; the controller asks for far more, so the cap binds and the step is about a fixed lr 1.6e-3).
# Otherwise as pair_cs1_tok_queue.sh: KL per token, b0 rule, budget 1x, seed cs1. GPUs 4-7, then math-4 (eval lane 62).
# Log: runs/delta-r1match-a16-queue.log
cd "$(dirname "$0")/../../.."
LOG=runs/delta-r1match-a16-queue.log
log() { echo "$(date +%m-%d\ %H:%M:%S) $*" >> $LOG; }
name=scale-qwen3-4b-delta-r1match-grpo-a16-cs1-kb
log "train start $name gpus 4,5,6,7"
ALPHA_MAX=16 CSEED=1 KL_BIAS=1 bash scripts/local/scale_study/run.sh 4,5,6,7 30 qwen3-4b delta-r1match grpo
log "train end $name rc=$? ckpt=$(ls -d runs/$name/checkpoints/iter_0000099 2>/dev/null)"
[[ -d runs/$name/checkpoints/iter_0000099 ]] || exit
bash scripts/local/math_eval/eval_ckpt.sh 4,5,6,7 62 $name
log "math4 end $name rc=$?"

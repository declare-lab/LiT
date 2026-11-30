#!/usr/bin/env bash
# Qwen3-4B Delta 0.05% GRPO, coordinate seed 2, KL budgeted per response (KL_UNIT=sequence) on GPUs 4-7, started once
# the Qwen3-8B queue has finished (runs/qwen3-8b-queue.log "ALL DONE"); run.sh itself waits for idle GPUs.
# Log: runs/cs2-klseq-queue.log
cd "$(dirname "$0")/../../.."
LOG=runs/cs2-klseq-queue.log
log() { echo "$(date +%m-%d\ %H:%M:%S) $*" >> $LOG; }
log "waiting for the 8B queue"
until grep -q "ALL DONE" runs/qwen3-8b-queue.log 2>/dev/null; do sleep 60; done
log "train start delta-0.05-grpo-cs2-klseq gpus 4,5,6,7"
CSEED=2 KL_UNIT=sequence bash scripts/local/scale_study/run.sh 4,5,6,7 22 qwen3-4b delta-0.05 grpo
log "train end rc=$? ckpt=$(ls -d runs/scale-qwen3-4b-delta-0.05-grpo-cs2-klseq/checkpoints/iter_0000099 2>/dev/null)"

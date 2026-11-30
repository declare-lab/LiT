#!/usr/bin/env bash
# Qwen3-8B-Base, Delta r16match / LoRA r16, fixed LR 1e-4 then 9e-5.
# Same cs1/no-KL/BF16/GRPO/100-step/16k protocol as the existing 2e-4 pair.
# Delta uses GPUs 4-7; LoRA waits for the existing 2e-4 LoRA math4 evaluation.
# Each train launcher includes MATH500/AIME25; math4 runs before the next LR.
set -uo pipefail
cd "$(dirname "$0")/../../.."
LOG=runs/fixedlr-8b-r16-1e-4-9e-5-queue.log
STATE=runs/fixedlr-8b-r16-1e-4-9e-5-queue
PREV=runs/fixedlr-8b-r16-pair-queue.log
mkdir -p "$STATE"
exec 9>"$STATE/queue.lock"
flock -n 9 || { echo "Queue already running" >&2; exit 1; }
log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >> "$LOG"; }
status() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$2" > "$STATE/$1.status"; }
lane() {
  local gpus=$1 train_lane=$2 method=$3 eval_lane=$4 lr name rc
  if [[ "$method" == lora-r16 ]]; then
    local prev=scale-qwen3-8b-lora-r16-grpo-cs1-nokl-lr2e-4
    status "$method" "waiting for $prev training and math4"
    log "waiting $method for previous 2e-4 training and math4"
    until grep -Fq "math4 end $prev" "$PREV" || {
      grep -Fq "train end $prev" "$PREV" && [[ ! -d runs/$prev/checkpoints/iter_0000099 ]];
    }; do sleep 30; done
  fi
  for lr in 1e-4 9e-5; do
    name=scale-qwen3-8b-$method-grpo-cs1-nokl-lr$lr
    if [[ -d runs/$name ]]; then
      log "STOP $method: existing run directory runs/$name; refusing to mix records"
      status "$method" "stopped: existing runs/$name"
      return 1
    fi
    status "$method" "launching $name on GPUs $gpus (launcher waits for GPUs to be idle)"
    log "train start $name gpus $gpus"
    env -u ALPHA_MAX -u KL_BUDGET_X -u DET -u KL_UNIT -u KL_BIAS \
      NOKL=1 LR_SET="$lr" CSEED=1 \
      bash scripts/local/scale_study/run.sh "$gpus" "$train_lane" qwen3-8b "$method" grpo
    rc=$?
    log "train end $name rc=$rc"
    if [[ $rc != 0 || ! -d runs/$name/checkpoints/iter_0000099 ]]; then
      status "$method" "failed training $name rc=$rc; lane stopped"
      log "STOP $method: training failed or final checkpoint missing for $name"
      return 1
    fi
    status "$method" "math4 $name"
    log "math4 start $name gpus $gpus"
    bash scripts/local/math_eval/eval_ckpt.sh "$gpus" "$eval_lane" "$name"
    rc=$?
    log "math4 end $name rc=$rc"
    if [[ $rc != 0 ]]; then
      status "$method" "failed math4 $name rc=$rc; lane stopped"
      return 1
    fi
  done
  status "$method" "done: both learning rates trained and evaluated"
  log "lane done $method"
}
log "QUEUE START: 4 jobs; LRs 1e-4 then 9e-5; cs1; 100 steps"
lane 4,5,6,7 10 delta-r16match 12 &
delta_pid=$!
lane 0,1,2,3 11 lora-r16 13 &
lora_pid=$!
wait "$delta_pid"; delta_rc=$?
wait "$lora_pid"; lora_rc=$?
if [[ $delta_rc == 0 && $lora_rc == 0 ]]; then
  log "ALL DONE"
else
  log "QUEUE FAILED delta_rc=$delta_rc lora_rc=$lora_rc"
  exit 1
fi

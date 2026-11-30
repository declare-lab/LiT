#!/usr/bin/env bash
# Four Qwen3.5-9B-Base runs: Delta/LoRA x GRPO/DAPO, fixed LR 2e-4.
# Wait for current 4B/8B LoRA DAPO training AND their six-benchmark evaluations.
set -uo pipefail
cd "$(dirname "$0")/../../.."
STATE=runs/recover-8b-math4-9b-lora-20261115
PREVIOUS=runs/fixedlr-dapo-8b-lora-r16-2e-4-gpu4567-queue
mkdir -p "$STATE"
exec 9>"$STATE/queue.lock"
flock -n 9 || { echo "Queue already running" >&2; exit 1; }
log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >> "$STATE/queue.log"; }
status() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$2" > "$STATE/$1.status"; }
wait_ready() {
  local method=$1 prerequisite=$2 state
  status "$method" "waiting for model and $prerequisite"
  while true; do
    [[ -e "$STATE/STOP" ]] && return 2
    state=$(cat "$STATE/model.status" 2>/dev/null || true)
    if [[ "$state" == failed:* ]]; then status "$method" "$state"; return 1; fi
    if [[ "$prerequisite" == 4b ]]; then
      if grep -Eq '^failed:|^done rc=[1-9]' "$PREVIOUS/4b-eval.status"; then
        status "$method" "blocked: preceding 4B evaluation failed"; return 1
      fi
      if [[ "$state" == ready ]] && grep -qx 'done rc=0' "$PREVIOUS/4b-eval.status"; then return 0; fi
    else
      if grep -q 'QUEUE FAILED' "$PREVIOUS/queue.log"; then
        status "$method" "blocked: preceding 8B queue failed"; return 1
      fi
      if [[ "$state" == ready ]] && grep -q ' ALL DONE$' "$PREVIOUS/queue.log"; then return 0; fi
    fi
    sleep 30
  done
}
lane() {
  local gpus=$1 lane=$2 method=$3 prerequisite=$4 algo name rc
  [[ $(cat runs/fixedlr-qwen3.5-9b-r16-2e-4-queue/model.status) == ready ]] || return 1
  for algo in grpo dapo; do
    [[ -e "$STATE/STOP" ]] && { status "$method" "stopped before next job"; return 2; }
    name=scale-qwen3.5-9b-$method-$algo-cs1-nokl-lr2e-4
    if [[ -e runs/$name || -e runs/eval-math4-$name ]]; then
      status "$method" "refusing to mix existing records for $name"; return 1
    fi
    status "$method" "training $name on GPUs $gpus"
    log "train start $name gpus $gpus"
    env -u ALPHA_MAX -u KL_BUDGET_X -u DET -u KL_UNIT -u KL_BIAS \
      NOKL=1 LR_SET=2e-4 CSEED=1 DAPO_OVERLONG_BUFFER_FRACTION=0.2 \
      bash scripts/local/scale_study/run.sh "$gpus" "$lane" qwen3.5-9b "$method" "$algo"
    rc=$?
    log "train end $name rc=$rc"
    if [[ $rc != 0 || ! -d runs/$name/checkpoints/iter_0000099 ]]; then
      status "$method" "failed training $name rc=$rc"; return 1
    fi
    [[ -e "$STATE/STOP" ]] && { status "$method" "stopped after training"; return 2; }
    status "$method" "math4 $name"
    bash scripts/local/math_eval/eval_ckpt.sh "$gpus" "$lane" "$name"
    rc=$?
    log "math4 end $name rc=$rc"
    if [[ $rc != 0 ]]; then status "$method" "failed math4 $name rc=$rc"; return 1; fi
  done
  status "$method" "done: GRPO and DAPO trained and evaluated"
}
log "RECOVERY START: finish trained 8B LoRA math4, then 9B LoRA GRPO/DAPO"
name=scale-qwen3-8b-lora-r16-dapo-cs1-nokl-lr2e-4
[[ $(cat runs/$name/checkpoints/latest_checkpointed_iteration.txt) == 99 ]] || exit 1
[[ ! -e runs/eval-math4-$name/eval_metrics.jsonl ]] || exit 1
until [[ -z "$(nvidia-smi -i 4,5,6,7 --query-compute-apps=pid --format=csv,noheader)" ]]; do sleep 30; done
status lora-r16 "8B LoRA math4 on GPUs 4-7"
log "math4 start $name"
bash scripts/local/math_eval/eval_ckpt.sh 4,5,6,7 12 "$name"
rc=$?
log "math4 end $name rc=$rc"
if [[ $rc != 0 ]]; then status lora-r16 "failed 8B math4 rc=$rc"; exit "$rc"; fi
lane 4,5,6,7 11 lora-r16 recovered
rc=$?
if [[ $rc == 0 ]]; then log "ALL DONE"; else log "QUEUE FAILED rc=$rc"; fi
exit "$rc"

#!/usr/bin/env bash
# Fixed LR 2e-4 DAPO comparison: Qwen3-4B-Base then Qwen3-8B-Base,
# Delta matched to LoRA r16, cs1, no KL step control, 100 steps, 16k responses.
# GPU lanes are independent. Each job includes MATH500/AIME25 then math4.
set -uo pipefail
cd "$(dirname "$0")/../../.."
STATE=runs/fixedlr-dapo-4b-8b-r16-2e-4-queue
LOG=$STATE/queue.log
mkdir -p "$STATE"
exec 9>"$STATE/queue.lock"
flock -n 9 || { echo "Queue already running" >&2; exit 1; }
log() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$*" >> "$LOG"; }
status() { printf '%s %s\n' "$(date -u +%Y-%m-%dT%H:%M:%SZ)" "$2" > "$STATE/$1.status"; }
lane() {
  local gpus=$1 train_lane=$2 method=$3 eval_lane=$4 model name rc
  for model in qwen3-4b qwen3-8b; do
    if [[ -e "$STATE/STOP" ]]; then
      status "$method" "stopped before next job by STOP marker"
      return 0
    fi
    name=scale-$model-$method-dapo-cs1-nokl-lr2e-4
    if [[ -d runs/$name ]]; then
      log "STOP $method: existing runs/$name; refusing to mix records"
      status "$method" "stopped: existing runs/$name"
      return 1
    fi
    status "$method" "launching $name on GPUs $gpus"
    log "train start $name gpus $gpus"
    env -u ALPHA_MAX -u KL_BUDGET_X -u DET -u KL_UNIT -u KL_BIAS \
      NOKL=1 LR_SET=2e-4 CSEED=1 DAPO_OVERLONG_BUFFER_FRACTION=0.2 \
      bash scripts/local/scale_study/run.sh "$gpus" "$train_lane" "$model" "$method" dapo
    rc=$?
    log "train end $name rc=$rc"
    if [[ $rc != 0 || ! -d runs/$name/checkpoints/iter_0000099 ]]; then
      status "$method" "failed training $name rc=$rc; lane stopped"
      return 1
    fi
    if [[ -e "$STATE/STOP" ]]; then
      status "$method" "stopped after training by STOP marker"
      return 0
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
  status "$method" "done: 4B and 8B DAPO trained and evaluated"
  log "lane done $method"
}
log "QUEUE START: 4B then 8B; Delta r16match and LoRA r16; DAPO; LR 2e-4; cs1; 100 steps"
lane 4,5,6,7 14 delta-r16match 12 &
delta_pid=$!
lane 0,1,2,3 15 lora-r16 13 &
lora_pid=$!
wait "$delta_pid"; delta_rc=$?
wait "$lora_pid"; lora_rc=$?
if [[ $delta_rc == 0 && $lora_rc == 0 ]]; then
  log "ALL DONE"
else
  log "QUEUE FAILED delta_rc=$delta_rc lora_rc=$lora_rc"
  exit 1
fi

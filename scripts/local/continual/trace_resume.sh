#!/usr/bin/env bash
# Resume TRACE sequences that stopped (finished rounds are skipped) on the next idle GPUs. GPUs are claimed with the
# ToolBench sweep's claim files (runs/toolbench-sweep/claim<g>) so the two queues do not share a GPU.
# Usage: trace_resume.sh "MODEL MODE LR LANE" ...   (script trace_seq.sh for instruct, trace_rounds.sh for base)
cd "$(dirname "$0")/../../.."
CLAIM=runs/toolbench-sweep; LOG=runs/trace-sweep; mkdir -p $CLAIM
idle() {
  [[ -z "$(nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader)" ]] || return 1
  ! ps -eo args | grep -qE "^bash scripts/local/continual/(trace_(seq|rounds)|toolbench_rounds)\.sh [a-z]+ [a-z]+ [0-9.e+-]+ $1 [0-9]+$"
}
free_gpu() {
  for g in 0 1 2 3 4 5 6 7; do
    [[ -e $CLAIM/claim$g ]] && continue
    # mkdir is atomic: two queues that both found the GPU idle cannot both claim it
    if idle $g; then sleep 60; idle $g && mkdir $CLAIM/claim$g 2>/dev/null && { echo $g; return; }; fi
  done
  return 1
}
for job in "$@"; do
  until G=$(free_gpu); do sleep 120; done
  read -r model mode lr lane <<< "$job"
  script=trace_rounds.sh; [[ $model == instruct && ${FIXED:-0} != 1 ]] && script=trace_seq.sh  # FIXED: trace_rounds.sh only
  (
    echo "$(date '+%F %T') resume $model $mode $lr on GPU $G"
    bash scripts/local/continual/$script $model $mode $lr $G $lane; rc=$?
    echo "$(date '+%F %T') end $model $mode $lr rc=$rc"
    rm -rf $CLAIM/claim$G
  ) >> $LOG/resume-$model-$mode-$lr$([[ ${FIXED:-0} == 1 ]] && echo -fixed).log 2>&1 &
  sleep 60
done
wait

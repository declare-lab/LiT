#!/usr/bin/env bash
# Run (or resume: finished rounds / evals are skipped) ToolBench continual-learning jobs on idle GPUs, with the
# StableToolBench services already up (stb_services.sh). Same GPU claims as toolbench_sweep.sh / trace_resume.sh.
# Usage: toolbench_jobs.sh FIRST_LANE "MODEL MODE LR" ...      Logs: runs/toolbench-sweep/<model>-<mode>-<lr>.log
cd "$(dirname "$0")/../../.."
LOG=runs/toolbench-sweep; mkdir -p $LOG
LANE=$1; shift
idle() {
  [[ -z "$(nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader)" ]] || return 1
  ! ps -eo args | grep -qE "^bash scripts/local/continual/(trace_(seq|rounds)|toolbench_rounds)\.sh [a-z]+ [a-z]+ [0-9.e+-]+ $1 [0-9]+$"
}
free_gpu() {
  for g in 0 1 2 3 4 5 6 7; do
    [[ -e $LOG/claim$g ]] && continue
    # mkdir is atomic: two queues that both found the GPU idle cannot both claim it
    if idle $g; then sleep 60; idle $g && mkdir $LOG/claim$g 2>/dev/null && { echo $g; return; }; fi
  done
  return 1
}
grep -q "services up" $LOG/services.log || { echo "StableToolBench services are not up" >&2; exit 1; }
for job in "$@"; do
  until G=$(free_gpu); do sleep 120; done
  read -r model mode lr <<< "$job"
  (
    echo "$(date '+%F %T') start $job on GPU $G lane $LANE"
    bash scripts/local/continual/toolbench_rounds.sh $model $mode $lr $G $LANE; rc=$?
    echo "$(date '+%F %T') end $job rc=$rc"
    rm -rf $LOG/claim$G
  ) >> $LOG/$model-$mode-$lr.log 2>&1 &
  LANE=$((LANE + 1))
  sleep 60
done
wait

#!/usr/bin/env bash
# ToolBench / StableToolBench sweep (same grids as TRACE: LoRA r1 1e-4 / 3e-4 / 1e-3, Delta 0.05% 3e-3 / 1e-2 / 3e-2,
# Qwen3-4B-Base and Instruct-2507), started after the TRACE sweeps: jobs go to whichever GPU has no compute process
# (checked every 2 min); the first free GPU hosts stb_services.sh. Logs: runs/toolbench-sweep/.
cd "$(dirname "$0")/../../.."
LOG=runs/toolbench-sweep; mkdir -p $LOG
JOBS=()
for model in instruct base; do
  for job in "delta 1e-2" "lora 3e-4" "delta 3e-3" "lora 1e-3" "delta 3e-2" "lora 1e-4"; do JOBS+=("$model $job"); done
done
idle() { # no compute process, no TRACE sequence assigned to the GPU (between rounds it briefly has no process)
  [[ -z "$(nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader)" ]] || return 1
  ! ps -eo args | grep -qE "^bash scripts/local/continual/trace_(seq|rounds)\.sh [a-z]+ [a-z]+ [0-9.e+-]+ $1 [0-9]+$"
}
free_gpu() { # an idle GPU not claimed by this sweep, idle on two checks a minute apart
  for g in 0 1 2 3 4 5 6 7; do
    [[ -e $LOG/claim$g ]] && continue
    if idle $g; then sleep 60; idle $g && { echo $g; return; }; fi
  done
  return 1
}
until G=$(free_gpu); do sleep 120; done
touch $LOG/claim$G
bash scripts/local/continual/stb_services.sh $G >> $LOG/services.log 2>&1 &
until grep -q "services up" $LOG/services.log; do sleep 10; done
i=0
for job in "${JOBS[@]}"; do
  until G=$(free_gpu); do sleep 120; done
  touch $LOG/claim$G
  read -r model mode lr <<< "$job"
  (
    echo "$(date '+%F %T') start $job on GPU $G"
    bash scripts/local/continual/toolbench_rounds.sh $model $mode $lr $G $((24 + i)); rc=$?
    echo "$(date '+%F %T') end $job rc=$rc"
    rm -f $LOG/claim$G
  ) >> $LOG/job$i.log 2>&1 &
  i=$((i + 1))
  sleep 60
done
wait

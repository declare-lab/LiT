#!/usr/bin/env bash
# Re-queue 1-GPU math-4 jobs that ended without eval_results.md (transient SGLang port clashes), up to 3 attempts each.
cd "$(dirname "$0")/../../.."
declare -A tries; seen=0
while ! grep -q "ALL DONE\|gpu0-7" runs/math4-queue.log; do
  mapfile -t L < <(grep " rc=" runs/math4-queue.log)
  for ((i=seen; i<${#L[@]}; i++)); do
    job=$(awk '{print $3}' <<<"${L[i]}")
    if [[ ! -f runs/eval-math4-$job/eval_results.md ]]; then
      tries[$job]=$(( ${tries[$job]:-0} + 1 ))
      if (( ${tries[$job]} <= 3 )) && ! grep -qx "$job" runs/math4-jobs.txt; then
        mkdir -p runs/eval-math4-failed; mv runs/eval-math4-$job runs/eval-math4-failed/$job-$(date +%H%M%S) 2>/dev/null
        flock runs/math4-jobs.txt bash -c "echo $job >> runs/math4-jobs.txt"; echo "$(date +%T) requeue $job (attempt ${tries[$job]})"
      fi
    fi
  done
  seen=${#L[@]}; sleep 30
done

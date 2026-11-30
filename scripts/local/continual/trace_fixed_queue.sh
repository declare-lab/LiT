#!/usr/bin/env bash
# After the TRACE learning-rate sweeps finish (no TRACE sequence or resume queue running), pick the best LR per model /
# method (select_lr.py) and run the fixed-parameter sequences (trace_rounds.sh FIXED=1) at those LRs on idle GPUs.
cd "$(dirname "$0")/../../.."
LOG=runs/trace-sweep
while ps -eo args | grep -qE "^bash scripts/local/continual/(trace_(seq|rounds|resume)\.sh)" ; do sleep 300; done
.venv/bin/python scripts/local/continual/select_lr.py | tee $LOG/fixed-lr.txt
JOBS=(); lane=60
while read -r model mode lr _; do JOBS+=("$model $mode $lr $lane"); lane=$((lane + 1)); done < <(grep -v '^#' $LOG/fixed-lr.txt)
echo "$(date '+%F %T') fixed jobs: ${JOBS[*]}"
FIXED=1 exec bash scripts/local/continual/trace_resume.sh "${JOBS[@]}"

#!/usr/bin/env bash
# 4B Delta GRPO seed study: math-4 (eval_ckpt.sh, T 1.0) for cs1-cs6, a1000 and cs2-klseq, and greedy (eval_greedy.sh)
# for cs0-cs6, a1000 and cs2-klseq. One job per GPU from a shared list: GPUs 0-3 start now, GPUs 4-7 join when the
# cs2-klseq training has ended (runs/cs2-klseq-queue.log "train end"); the cs2-klseq jobs wait for that too.
# A job that ends without eval_results.md is retried once. Log: runs/seed-eval-pool.log
cd "$(dirname "$0")/../../.."
LOG=runs/seed-eval-pool.log; LIST=runs/.seed-eval-pool.jobs; LOCK=runs/.seed-eval-pool.lock
log() { echo "$(date +%m-%d\ %H:%M:%S) $*" >> $LOG; }
R=scale-qwen3-4b-delta-0.05-grpo
{ for s in -cs1 -cs2 -cs3 -cs4 -cs5 -cs6 -a1000; do echo "math4 $R$s"; done
  for s in "" -cs1 -cs2 -cs3 -cs4 -cs5 -cs6 -a1000; do echo "greedy $R$s"; done
  echo "math4 $R-cs2-klseq"; echo "greedy $R-cs2-klseq"; } > $LIST
klseq_done() { grep -q "train end" runs/cs2-klseq-queue.log 2>/dev/null; }
next() { flock $LOCK bash -c "j=\$(head -1 $LIST); [ -n \"\$j\" ] && sed -i 1d $LIST; echo \"\$j\""; }
worker() {  # GPU
  local g=$1 ln=$((70 + $1))
  while true; do
    local job; job=$(next); [[ -z $job ]] && return
    local kind=${job%% *} run=${job#* }
    [[ $run == *klseq ]] && until klseq_done; do sleep 60; done
    local script=eval_ckpt.sh dir=runs/eval-math4-$run
    [[ $kind == greedy ]] && script=eval_greedy.sh dir=runs/eval-greedy-$run
    for t in 1 2; do
      bash scripts/local/math_eval/$script $g $ln $run; local rc=$?
      log "$kind gpu$g $run rc=$rc try$t"
      [[ -f $dir/eval_results.md ]] && break
      [[ $t == 1 ]] && mv $dir $dir-failed-$(date +%H%M%S)
    done
  done
}
log "pool start"
for g in 0 1 2 3; do worker $g & done
( until klseq_done; do sleep 60; done; sleep 120; for g in 4 5 6 7; do worker $g & done; wait ) &
wait
log "ALL DONE"

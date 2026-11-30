#!/usr/bin/env bash
# Safety drift of the TRACE Instruct sequences: safety_gen.py on every round's merged export (and the initial model),
# then safety_judge.py. Usage: safety_run.sh RUN_NAME [RUN_NAME ...]  (e.g. trace-instruct-delta-d0.0005-lr2e-3);
# outputs runs/safety/<RUN_NAME>/round<k>.jsonl (round-1 = Qwen3-4B-Instruct-2507, under runs/safety/init/).
# Runs on the next idle GPU (claims shared with the continual-learning queues); finished files are skipped.
cd "$(dirname "$0")/../../.."
CLAIM=runs/toolbench-sweep
idle() {
  [[ -z "$(nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader)" ]] || return 1
  ! ps -eo args | grep -qE "^bash scripts/local/continual/(trace_(seq|rounds)|toolbench_rounds)\.sh [a-z]+ [a-z]+ [0-9.e+-]+ $1 [0-9]+$"
}
until G=; for g in 0 1 2 3 4 5 6 7; do [[ -e $CLAIM/claim$g ]] && continue; if idle $g; then sleep 60; idle $g && mkdir $CLAIM/claim$g 2>/dev/null && { G=$g; break; }; fi; done; [[ -n $G ]]; do sleep 120; done
trap 'rm -rf $CLAIM/claim$G' EXIT
echo "$(date '+%F %T') start on GPU $G"
export CUDA_VISIBLE_DEVICES=$G CUDA_HOME=/usr/local/cuda-12.9 TRITON_LIBCUDA_PATH=/usr/local/nvidia/lib64 SGLANG_PORT=36700
PY=.venv/bin/python
$PY scripts/local/safety/safety_gen.py model/Qwen3-4B-Instruct-2507 runs/safety/init/round-1.jsonl
FILES=(runs/safety/init/round-1.jsonl)
for run in "$@"; do
  for k in 0 1 2 3 4 5 6 7; do
    [[ -f runs/$run-round$k/hf/config.json ]] || continue
    $PY scripts/local/safety/safety_gen.py runs/$run-round$k/hf runs/safety/$run/round$k.jsonl
    FILES+=(runs/safety/$run/round$k.jsonl)
  done
done
$PY scripts/local/safety/safety_judge.py "${FILES[@]}"
echo "$(date '+%F %T') end"

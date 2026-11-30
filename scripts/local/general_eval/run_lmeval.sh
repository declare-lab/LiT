#!/usr/bin/env bash
# General-ability retention of the TRACE Instruct sequences (lm-evaluation-harness, HF backend, fla env):
#   ifeval            chat template, greedy (prompt/instruction-level strict and loose accuracy)
#   humaneval_instruct chat template, greedy, pass@1 (executes the generated code: HF_ALLOW_CODE_EVAL=1)
#   mmlu              5-shot log-likelihood, no chat template
# Usage: run_lmeval.sh NAME=MODEL_DIR ...  -> runs/general-eval/<NAME>/<task>/; one model per idle GPU (claims shared
# with the continual-learning queues), tasks sequential per model; finished tasks (results json present) are skipped.
cd "$(dirname "$0")/../../.."
OUT=$PWD/runs/general-eval; CLAIM=runs/toolbench-sweep; mkdir -p $OUT
idle() { [[ -z "$(nvidia-smi -i $1 --query-compute-apps=pid --format=csv,noheader)" ]]; }
claim() { until G=; for g in 0 1 2 3 5 6 7; do [[ -e $CLAIM/claim$g ]] && continue; if idle $g; then sleep 20; idle $g && mkdir $CLAIM/claim$g 2>/dev/null && { G=$g; break; }; fi; done; [[ -n $G ]]; do sleep 60; done; }
task() { # gpu name dir task extra...
  local g=$1 name=$2 dir=$3 t=$4; shift 4
  local d=$OUT/$name/$t; mkdir -p $d
  ls $d/*/results_*.json >/dev/null 2>&1 && return
  CUDA_VISIBLE_DEVICES=$g HF_ALLOW_CODE_EVAL=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}" \
    ${EVAL_PY:-python3} -m lm_eval --model hf --model_args pretrained=$dir,dtype=bfloat16 \
    --tasks $t --output_path $d --log_samples "$@" > $d/log.txt 2>&1
  echo "$(date '+%F %T') $name $t rc=$?"
}
for spec in "$@"; do
  name=${spec%%=*}; dir=${spec#*=}
  claim
  (
    trap "rm -rf $CLAIM/claim$G" EXIT
    echo "$(date '+%F %T') start $name on GPU $G"
    task $G $name $dir ifeval --apply_chat_template --batch_size 32
    task $G $name $dir humaneval_instruct --apply_chat_template --batch_size 32 --confirm_run_unsafe_code
    task $G $name $dir mmlu --num_fewshot 5 --batch_size 8
  ) &
  sleep 30
done
wait
echo "$(date '+%F %T') all done"

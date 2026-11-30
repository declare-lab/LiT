#!/usr/bin/env bash
# StableToolBench evaluation of one checkpoint (usage: stb_eval.sh MODEL_DIR OUT_DIR GPU LANE FORMAT).
# Needs stb_services.sh running. FORMAT chat (instruct models: OpenAI tool calling, --tool-call-parser qwen25) or raw
# (base models: ToolLLaMA text format, see stb_infer.py). Serves MODEL_DIR on GPU with SGLang (port 41000 + 10 LANE),
# runs CoT@1 on the six solvable test groups (StableToolBench defaults: max_observation_length 1024,
# single_chain_max_step 50, max_query_count 200; 16 threads; tools from the StableToolBench cache release), converts the
# answers (toolbench/tooleval/convert_to_answer_format.py, method CoT@1) and scores FAC with the shared evaluator.
# Output: OUT_DIR/answer/<group>/, OUT_DIR/converted/<group>.json, OUT_DIR/fac.json. Finished groups are kept.
set -euo pipefail
MODEL=$1; OUT=$2; GPU=$3; LANE=$4; FORMAT=$5
cd "$(dirname "$0")/../../.."
ROOT=$PWD
STB=$ROOT/third_party/StableToolBench
PY=${STB_PY:-python3}
PORT=$((41000 + LANE * 10))  # clear of sft_round.sh (15000/20000 + 500 LANE) and generate.py ports
GROUPS_=(G1_instruction G1_category G1_tool G2_instruction G2_category G3_instruction)
mkdir -p "$OUT"
[[ -f $OUT/fac.json ]] && exit 0
PARSER=(); [[ $FORMAT == chat ]] && PARSER=(--tool-call-parser qwen25)
CUDA_VISIBLE_DEVICES=$GPU CUDA_HOME=/usr/local/cuda-12.9 TRITON_LIBCUDA_PATH=/usr/local/nvidia/lib64 \
  .venv/bin/python -m sglang.launch_server --model-path "$MODEL" --served-model-name candidate --host 127.0.0.1 \
  --port $PORT --mem-fraction-static 0.8 --context-length 32768 --random-seed 42 "${PARSER[@]}" > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
  kill -0 $SERVER 2>/dev/null || { echo "candidate server died, see $OUT/server.log" >&2; exit 1; }
  sleep 10
done
BACKBONE=(--backbone_model chatgpt_function --chatgpt_model candidate); [[ $FORMAT == raw ]] && BACKBONE=(--backbone_model toolllama --model_path "$MODEL")
cd "$STB"
for g in "${GROUPS_[@]}"; do
  mkdir -p "$OUT/answer/$g"
  SERVICE_URL=http://127.0.0.1:8080/virtual PYTHONPATH=$STB $PY "$ROOT/scripts/local/continual/stb_infer.py" "$FORMAT" \
    "http://127.0.0.1:$PORT" "${BACKBONE[@]}" --tool_root_dir "$ROOT/data/raw/toolbench/server_cache/tools" \
    --method CoT@1 --input_query_file "solvable_queries/test_instruction/$g.json" --output_answer_file "$OUT/answer/$g" \
    --num_thread 16 --disable_tqdm > "$OUT/answer/$g.log" 2>&1
done
mkdir -p "$OUT/converted"
# the converter indexes "function_call" whenever the key exists and needs a non-empty "tool_calls" (an unparsable
# <tool_call> comes back as []): drop null / empty ones (answers written before stb_infer.py did so itself)
$PY - "$OUT/answer" <<'PYEOF'
import glob, json, sys
for f in glob.glob(f"{sys.argv[1]}/*/*.json"):
    d = json.load(open(f))
    msgs = [m for c in d.get("answer_generation", {}).get("train_messages", []) for m in c]
    drop = lambda m: [k for k in ("function_call", "tool_calls") if k in m and not m[k]]  # noqa: E731
    if any(drop(m) for m in msgs):
        for m in msgs:
            for k in drop(m):
                del m[k]
        json.dump(d, open(f, "w"))
PYEOF
cd "$STB/toolbench/tooleval"
for g in "${GROUPS_[@]}"; do
  $PY convert_to_answer_format.py --answer_dir "$OUT/answer/$g" --method CoT@1 --output "$OUT/converted/$g.json" \
    > "$OUT/converted/$g.log" 2>&1
done
kill $SERVER 2>/dev/null || true
$PY "$ROOT/scripts/local/continual/stb_fac.py" http://127.0.0.1:12400 "$OUT/converted" "$OUT/fac.json" > "$OUT/fac.log" 2>&1
tail -1 "$OUT/fac.log"

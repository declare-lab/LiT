#!/usr/bin/env bash
# Shared StableToolBench services on one GPU (usage: stb_services.sh GPU), kept running for every evaluation:
#   :12345  SGLang, stabletoolbench/MirrorAPI-Cache (Qwen2.5-7B API simulator), served as
#           simulation-250123-qwen25-mixed (the name main_mirrorapi_cache.py requests)
#   :8080   StableToolBench virtual API server (server/main_mirrorapi_cache.py; config_mirrorapi_cache.yml), the
#           SERVICE_URL http://127.0.0.1:8080/virtual of the inference runner; every API call is simulated
#   :12400  SGLang, stabletoolbench/Evaluator (Llama-3.1-8B FAC judge)
# Logs in runs/stb-services/. Fully local: no OpenAI / RapidAPI / ToolBench key.
set -euo pipefail
GPU=$1
cd "$(dirname "$0")/../../.."
ROOT=$PWD
LOG=$ROOT/runs/stb-services; mkdir -p "$LOG"
export CUDA_VISIBLE_DEVICES=$GPU CUDA_HOME=/usr/local/cuda-12.9 TRITON_LIBCUDA_PATH=/usr/local/nvidia/lib64
.venv/bin/python -m sglang.launch_server --model-path model/MirrorAPI-Cache --served-model-name simulation-250123-qwen25-mixed \
  --host 127.0.0.1 --port 12345 --mem-fraction-static 0.42 --random-seed 42 > "$LOG/mirrorapi.log" 2>&1 &
sleep 60
.venv/bin/python -m sglang.launch_server --model-path model/Evaluator --served-model-name evaluator \
  --host 127.0.0.1 --port 12400 --mem-fraction-static 0.42 --random-seed 42 > "$LOG/evaluator.log" 2>&1 &
for port in 12345 12400; do
  until curl -sf "http://127.0.0.1:$port/health" > /dev/null; do sleep 10; done
done
cd third_party/StableToolBench/server
${STB_PY:-python3} main_mirrorapi_cache.py > "$LOG/virtual_api.log" 2>&1 &
until curl -s -o /dev/null "http://127.0.0.1:8080/docs"; do sleep 5; done
echo "services up"
wait

#!/usr/bin/env bash
# LoRA r16 lr 1e-4 + realized-KL step control (same budget as Delta) under a 24 GB (RTX 4090) memory budget on a single GPU (usage: lora_1gpu_24g_kl.sh [GPU] [LANE]).
# Same rollout/training settings as w8a16_1gpu_8k.sh (LOW_MEM=1: FP8-stored base, W8A16, chunked log-probs,
# trainer offload, KV 90k tokens, 32 running requests, 512-token prefill, 8k responses); holds the rest of the
# GPU with gpu_blocker.py for the duration of the run.
S="$(cd "$(dirname "$0")" && pwd)"
GPU=${1:-5}; LANE=${2:-4}
cd "$S/../../.."
until [[ -z "$(nvidia-smi -i $GPU --query-compute-apps=pid --format=csv,noheader)" ]]; do sleep 60; done
CUDA_VISIBLE_DEVICES=$GPU LEAVE_MIB=24564 .venv/bin/python $S/gpu_blocker.py &
BLOCKER=$!
until [[ "$(nvidia-smi -i $GPU --query-gpu=memory.free --format=csv,noheader,nounits)" -lt 30000 ]]; do sleep 5; done
export EXTRA_KL="--delta-rl-kl-control realized --delta-rl-kl-budget 3e-4 --delta-rl-kl-budget-final 3e-5 --delta-rl-kl-budget-steps 300 --delta-rl-kl-alpha-max 100"; TAG=-klcross-b3e-4
bash $S/fp8_run_nowait.sh $GPU $LANE qwen3-4b-base-fp8-lora-r16-w8a16-1gpu-r8k-p512-b256-t1.0-lr1e-4${TAG:-} lora \
  NUM_GPUS=1 LOW_MEM=1 PRECISION=bf16 TRAIN_RESPONSE_LEN=8192 SLIME_DEBUG_UNTRACKED_MEM=1
kill $BLOCKER

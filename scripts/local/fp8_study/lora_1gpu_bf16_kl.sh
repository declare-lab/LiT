#!/usr/bin/env bash
# LoRA r16 lr 1e-4 + realized-KL step control (same budget as Delta) on one GPU with the same training/rollout settings as lora_1gpu_24g.sh, but BF16 trainer base,
# BF16 rollout checkpoint and full logits (no memory limit) (usage: lora_1gpu_bf16_kl.sh [GPU] [LANE]).
S="$(cd "$(dirname "$0")" && pwd)"
GPU=${1:-6}; LANE=${2:-5}
ROOT="$(cd "$S/../../.." && pwd)"
KLARGS="--delta-rl-kl-control realized --delta-rl-kl-budget 3e-4 --delta-rl-kl-budget-final 3e-5 --delta-rl-kl-budget-steps 300 --delta-rl-kl-alpha-max 100"; TAG=-klcross-b3e-4
EXTRA_KL="${KLARGS:-} --offload-train --sglang-max-total-tokens 90000 --sglang-max-running-requests 32 --sglang-chunked-prefill-size 512 --sglang-max-prefill-tokens 512 --sglang-schedule-conservativeness 1.5" \
  bash $S/fp8_run.sh $GPU $LANE qwen3-4b-base-bf16-lora-r16-1gpu-r8k-p512-b256-t1.0-lr1e-4${TAG:-} lora \
  NUM_GPUS=1 PRECISION=bf16 HF_CHECKPOINT=$ROOT/model/Qwen3-4B-Base TRAIN_RESPONSE_LEN=8192 MAX_TOKENS_PER_GPU=10240 \
  SGLANG_MEM_FRACTION=0.75 NCCL_MAX_NCHANNELS=1

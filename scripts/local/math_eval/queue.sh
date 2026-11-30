#!/usr/bin/env bash
# Math-4 eval queue: 1-GPU jobs on GPUs 1-7 (flock job list), then the three 27B jobs on all 8 GPUs
# (stops the 27B judge sglang on GPU 0 first). Log: runs/math4-queue.log
cd "$(dirname "$0")/../../.."
Q=runs/math4-jobs.txt
cat > $Q <<J
base-qwen3-4b
base-qwen3-4b-fp8
base-qwen2.5-math-7b
scale-qwen3-4b-delta-0.05-grpo
scale-qwen3-4b-delta-0.05-dapo
scale-qwen3-4b-lora-r1-dapo
scale-qwen3-4b-logra-r1-dapo
scale-qwen2.5-math-7b-delta-0.05-grpo
scale-qwen2.5-math-7b-delta-0.05-dapo
scale-qwen2.5-math-7b-lora-r1-grpo
scale-qwen2.5-math-7b-lora-r1-dapo
scale-qwen2.5-math-7b-logra-r1-grpo
scale-qwen2.5-math-7b-logra-r1-dapo
qwen3-4b-base-fp8-delta-adapter-d0.0005-klcross-b3e-4-w8a16-1gpu-r8k-p512-b256-t1.0
qwen3-4b-base-fp8-lora-r16-w8a16-1gpu-r8k-p512-b256-t1.0-lr1e-4-klcross-b3e-4
qwen3-4b-base-fp8-lora-r16-w8a16-1gpu-r8k-p512-b256-t1.0-lr1e-4
qwen3-4b-base-bf16-logra-r1-klfd-b256-t1.0
qwen3-4b-base-bf16-logra-r16-klfd-b256-t1.0
qwen3-4b-base-fp8-logra-r1-klfd-b256-t1.0
qwen3-4b-base-fp8-logra-r16-klfd-b256-t1.0
qwen3-4b-base-bf16-full-b256-t1.0-lr1e-6
qwen3-4b-base-fp8-full-b256-t1.0-lr1e-6
delta-rl-rtx4090
J
worker() { local g=$1
  while true; do
    local job; job=$(flock $Q bash -c "head -1 $Q; sed -i 1d $Q")
    [[ -z $job ]] && break
    if [[ $job == delta-rl-rtx4090 && ! -d model/delta-rl-rtx4090 ]]; then echo "$(date +%T) skip $job (not downloaded)"; continue; fi
    bash scripts/local/math_eval/eval_ckpt.sh $g $((40 + g)) $job; echo "$(date +%T) gpu$g $job rc=$?"
  done
}
for g in 1 2 3 4 5 6 7; do worker $g & sleep 20; done
wait
pkill -f "sglang.launch_server.*30500" ; sleep 30
for job in base-qwen3.8-27b scale-qwen3.8-27b-delta-0.05-grpo scale-qwen3.8-27b-lora-r1-grpo; do
  bash scripts/local/math_eval/eval_ckpt.sh 0,1,2,3,4,5,6,7 48 $job; echo "$(date +%T) gpu0-7 $job rc=$?"
done
echo ALL DONE

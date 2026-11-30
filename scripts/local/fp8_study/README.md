# FP8 / single-card Delta-RL study (2026-10-27 ~ 10-28, see EXPERIMENT_RESULTS.md)

| file | purpose |
|---|---|
| `fp8_run.sh GPUS LANE NAME MODE [KEY=VALUE...]` | FP8 study launcher (Qwen3-4B-Base, FP8 rollout checkpoint, 32x8, T=1.0, 100 steps); waits for free GPUs |
| `fp8_run_nowait.sh` | same, starts immediately (used with `gpu_blocker.py`) |
| `delta_mlp_only.sh [GPUS]` | MLP-only Delta FP8 + FP8 base (4 GPUs) |
| `delta_layers.sh LAYERS [GPUS] [LANE]` | Delta FP8 + FP8 base with the delta only in LAYERS (`--delta-rl-layers`), 4 GPUs |
| `fp8_1gpu_8k.sh [GPU]` | single-GPU 8k Delta FP8 with all memory reductions (predates `LOW_MEM=1`) |
| `w8a16_1gpu_8k.sh [GPU]` | 24 GB (RTX 4090) emulation: W8A16, KV 90k tokens; start `gpu_blocker.py` first |
| `lora_1gpu_24g.sh [GPU] [LANE]` | LoRA r16 lr 1e-4 under a 24 GB budget (LOW_MEM=1, W8A16, own blocker) |
| `lora_1gpu_bf16.sh [GPU] [LANE]` | same LoRA training settings, BF16 base and rollout, no memory limit |
| `lora_1gpu_24g_kl.sh` / `lora_1gpu_bf16_kl.sh` | the two LoRA runs above + realized-KL step control (Delta's budget 3e-4 -> 3e-5, alpha <= 100) |
| `gpu_blocker.py` | `LEAVE_MIB=24564 CUDA_VISIBLE_DEVICES=4 python gpu_blocker.py`: holds memory so only LEAVE_MIB stay free |
| `mem_sampler.sh GPU` | per-process device memory every 5 s |
| `gradlog_30step.sh [GPU]` | 30-step run saving per-step Delta gradients (`SLIME_DEBUG_DELTA_GRADS=1`) |
| `analyze_delta_grads.py RUN_DIR` | per-layer RMS(grad)/RMS(W) and step-to-step cosine from those gradients |
| `eval_layers.sh GPU LANE LAYERS [RUN]` + `eval_math500_16k.yaml` | MATH-500 with the trained delta kept only in LAYERS (post-hoc ablation; abandoned: a jointly trained delta cannot be judged by removing layers) |
| `eval_mmlu.sh GPU LANE RUN` | MMLU-1000 (`scripts/local/eval_mmlu.yaml`) of a run's step-100 checkpoint or `base-bf16` / `base-fp8` |
| `eval_mmlu_queue.sh` | waits until no training job is left, then MMLU for every finished run on 8 GPUs |
| `nccl_comm_mem.py` | device memory of a single-rank NCCL communicator (389 MB; 10.7 MB with `NCCL_MAX_NCHANNELS=1`) |

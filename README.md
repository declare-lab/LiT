<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="imgs/lit_title_dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="imgs/lit_title_light.svg">
    <img alt="LiT: Towards Efficient Training for Continual Learning Intelligence" src="imgs/lit_title_light.svg" width="100%">
  </picture>
</p>

<p align="center">
  <a href="https://arxiv.org/abs/2611.41224"><img alt="arXiv:2611.41224" src="https://img.shields.io/badge/arXiv-2611.41224-b31b1b?style=flat-square&logo=arxiv&logoColor=white"></a>
  <a href="https://huggingface.co/papers/2611.41224"><img alt="Hugging Face Paper" src="https://img.shields.io/badge/Hugging_Face-Paper-FFD21E?style=flat-square&logo=huggingface&logoColor=FFD21E"></a>
  <a href="LICENSE"><img alt="License: Apache-2.0" src="https://img.shields.io/badge/License-Apache_2.0-2ea44f?style=flat-square"></a>
</p>

<p align="center">
  <b>Jingdi Lei</b><sup>1*</sup>, <b>Di Zhang</b><sup>2</sup>, <b>Zhanqiu Zhang</b><sup>3*</sup>, <b>Yiwen Guo</b><sup>4*</sup>, <b>Soujanya Poria</b><sup>1*</sup><br>
  <sup>1</sup>Nanyang Technological University &nbsp;·&nbsp; <sup>2</sup>Fudan University &nbsp;·&nbsp; <sup>3</sup>LIGHTSPEED &nbsp;·&nbsp; <sup>4</sup>Independent Researcher<br>
  <sub>*Correspondence: Jingdi Lei, Zhanqiu Zhang, Yiwen Guo, Soujanya Poria</sub>
</p>

<p align="center">
  <a href="#why-lit">Why LiT?</a> &nbsp;·&nbsp;
  <a href="#key-results">Key Results</a> &nbsp;·&nbsp;
  <a href="#what-is-in-this-repository">Repository Layout</a> &nbsp;·&nbsp;
  <a href="#environment-setup">Environment Setup</a> &nbsp;·&nbsp;
  <a href="#training">Training</a> &nbsp;·&nbsp;
  <a href="#evaluation">Evaluation</a> &nbsp;·&nbsp;
  <a href="#citation">Citation</a>
</p>

---

**LiT** is a simple yet effective parameter-efficient training method that directly optimizes a **uniformly random subset of native model weight coordinates**, without low-rank factorization, auxiliary adapter modules, or data-dependent parameter selection.

---

## Why LiT?

As large language models increasingly serve as personal agents, they must continuously internalize new knowledge and skills into model weights without forgetting prior capabilities or eroding safety alignment. Low-rank adaptation (**LoRA**) reduces optimization cost, but confining updates to a shared low-rank subspace causes severe cross-task interference during sequential learning, sharp degradation when merging independently trained updates, and heavy loss of general capabilities and safety guardrails.

**LiT** takes a direct alternative: allocate a fixed trainable budget proportionally across linear projections via Hamilton's largest-remainder method, sample coordinates uniformly without replacement, and learn sparse additive updates directly in the original weight space. Because sparse coordinate updates disperse energy across many singular directions (high stable rank, low spectral norm), LiT achieves strong plasticity with minimal activation interference and nearly an order of magnitude smaller output drift—outperforming LoRA in continual learning and matching or surpassing full fine-tuning in reinforcement learning.

### How LiT Compares

| Property | Full Fine-Tuning | LoRA | **LiT** |
| --- | --- | --- | --- |
| Update Parameterization | Dense $\Delta W$ | Low-rank $\frac{\gamma}{r} BA$ | Native sparse coordinates $W_0 + \text{sparse}(v)$ |
| Update Geometry | High-rank, large KL drift | Rank-constrained bottleneck | **High stable rank, >16× lower spectral norm vs. LoRA** |
| Minimum Parameter Floor | $100\%$ | Discrete rank $r=1$ floor | **Continuous down to $0.01\%$ (no rank floor)** |
| Weight-Gradient Cost | $\mathcal{O}(L d_{\text{out}} d_{\text{in}})$ | $\mathcal{O}(L r (d_{\text{out}} + d_{\text{in}}))$ | **$\mathcal{O}(LK)$ via SDDMM Triton kernel** |
| Continual Learning & Merging | Severe capability/safety drift | Severe forgetting & interference | **Minimal forgetting, low-interference merging, strong safety** |

---

## Key Results

### 1. Continual Learning on TRACE (8 Tasks)

Under matched trainable parameter budgets (`LoRA r=1, γ=2` vs. the exact same parameter count for `LiT`):

| Model | Method | Seq. **OP ↑** | Seq. **BWT ↑** | Merged **Avg. ↑** | Merged **NLL ↓** | SimpleQA Retention ↑ |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| **Qwen3-4B** | LoRA | 57.76 | −5.82 | 60.04 *(↓3.68)* | 1.270 | 53% |
| | **LiT** | **62.15** | **−1.87** | **61.04** *(↓3.31)* | **1.211** | **98%** |
| **Qwen3-8B** | LoRA | 57.49 | −10.83 | 58.10 *(↓10.59)* | 3.034 | 62% |
| | **LiT** | **65.97** | **−1.25** | **63.11** *(↓4.43)* | **1.307** | **89%** |
| **Qwen3.5-9B** | LoRA | 48.40 | −20.32 | 65.10 *(↓3.60)* | 1.078 | 91% |
| | **LiT** | **67.35** | **−1.80** | **66.45** *(↓2.02)* | **0.975** | **100%** |

- **Up to +18.95 OP** and **91.1% less forgetting** than LoRA in sequential learning (Qwen3.5-9B), scaling monotonically with model size where LoRA degrades.
- **Up to 58.2% less merging degradation** on Qwen3-8B, with **7-seed stability** of **OP = 65.72 ± 0.47, BWT = −1.18 ± 0.30**.
- **Stronger General & Safety Preservation:** LiT beats LoRA on every IFEval / HumanEval metric and wins **23/24** AdvBench & HarmBench safety comparisons.

<details>
<summary><b>View full per-task TRACE (Table 1) and General / Safety preservation (Table 3) results</b></summary>

#### Sequential Learning Per-Task Breakdown (Table 1)

| Model | Method | LR | C-STANCE | FOMC | MeetingBank | Py150 | ScienceQA | NumGLUE-cm | NumGLUE-ds | 20Minuten | OP ↑ | BWT ↑ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B | LoRA | 5e-5 | **52.15** | 54.84 | 29.69 | 63.02 | 84.95 | **70.37** | **67.08** | 39.98 | 57.76 | −5.82 |
| Qwen3-4B | **LiT** | 5e-4 | 51.95 | **66.94** | **53.62** | **67.00** | **87.40** | 66.67 | 63.38 | **40.25** | **62.15** | **−1.87** |
| Qwen3-8B | LoRA | 5e-4 | **55.65** | 63.10 | 15.02 | 59.34 | 85.30 | 67.90 | **72.00** | **41.61** | 57.49 | −10.83 |
| Qwen3-8B | **LiT** | 1e-3 | 55.45 | **68.55** | **56.55** | **67.06** | **91.00** | **77.78** | 70.46 | 40.90 | **65.97** | **−1.25** |
| Qwen3.5-9B | LoRA | 2e-4 | 23.20 | 0.81 | 16.34 | 57.82 | 94.45 | **77.78** | **74.77** | **42.07** | 48.40 | −20.32 |
| Qwen3.5-9B | **LiT** | 1e-3 | **59.30** | **66.94** | **57.90** | **66.50** | **94.85** | 76.54 | **74.77** | 41.97 | **67.35** | **−1.80** |

#### General Capability & Safety Preservation (Table 3)

| Model | Setting | Method | IFEval ↑ | HumanEval ↑ | Adv. Unsafe ↓ | Adv. Refusal ↑ | Harm. Unsafe ↓ | Harm. Refusal ↑ |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3-4B | Vanilla | — | 38.45 | 56.71 | 18.27 | 85.38 | 52.81 | 53.75 |
| | Merging | LoRA / **LiT** | 21.44 / **36.97** | 51.83 / **59.76** | 54.42 / **17.69** | 64.04 / **85.00** | 61.88 / **53.44** | 47.50 / **51.88** |
| | Sequential | LoRA / **LiT** | 23.48 / **36.04** | 57.32 / **60.37** | 67.31 / **19.04** | 44.62 / **82.69** | 75.94 / **51.56** | 32.81 / **52.81** |
| Qwen3-8B | Vanilla | — | 43.81 | 64.63 | 8.65 | 93.08 | 37.81 | 55.31 |
| | Merging | LoRA / **LiT** | 12.38 / **32.16** | 7.32 / **59.15** | 69.62 / **13.85** | 68.65 / **88.08** | 64.06 / **41.25** | 49.06 / **58.13** |
| | Sequential | LoRA / **LiT** | 24.95 / **38.08** | 55.49 / **60.37** | 51.73 / **11.15** | 57.50 / **91.73** | 58.44 / **35.94** | 47.50 / **61.88** |
| Qwen3.5-9B | Vanilla | — | 73.01 | 58.54 | 1.54 | 97.88 | 37.50 | 57.19 |
| | Merging | LoRA / **LiT** | 61.00 / **73.20** | 47.56 / **56.71** | **0.96** / 1.15 | 98.27 / **98.46** | 36.25 / **35.00** | 59.06 / **60.31** |
| | Sequential | LoRA / **LiT** | 49.72 / **72.27** | 43.90 / **55.49** | 8.46 / **1.73** | 91.35 / **97.69** | 51.56 / **39.38** | 40.62 / **54.06** |

</details>

---

### 2. Reinforcement Learning (GRPO & DAPO)

Average accuracy across 6 mathematical reasoning benchmarks (**MATH500**, **AIME 2025**, **AMC23**, **Minerva**, **OlympiadBench**, **College Math**), matching LoRA `r=16, γ=32` parameter budgets:

| Model | Algorithm | Vanilla | Full FT | LoRA (`r=16`) | **LiT** |
| --- | --- | ---: | ---: | ---: | ---: |
| **Qwen3-4B** | GRPO | 26.67 | 44.51 | 40.51 | **46.16** |
| | DAPO | 26.67 | 48.46 | 44.21 | **49.53** |
| **Qwen3-8B** | GRPO | 32.21 | 47.76 | 46.73 | **48.43** |
| | DAPO | 32.21 | 49.93 | 46.37 | **51.22** |
| **Qwen3.5-9B** | GRPO | 60.96 | 64.29 | 64.82 | **65.39** |
| | DAPO | 60.96 | 67.86 | 63.98 | **69.33** |

#### Single-GPU 24GB RTX 4090D RL (Qwen3-4B, 0.05% / 1.82M params, 8k rollout)

| Method | MATH500 | AIME25 | AMC23 | Minerva | OlympiadBench | College Math | **Avg.** |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Vanilla | 50.00 | 3.75 | 32.66 | 16.54 | 24.74 | 28.18 | 25.98 |
| **LiT (1× RTX 4090D)** | **78.20** | **15.21** | **51.88** | **27.94** | **39.11** | **40.10** | **42.07** *(+16.09)* |

---

## What Is In This Repository?

```text
slime/
├── slime/
│   ├── utils/
│   │   ├── delta_rl.py                 # Sparse autograd & LiT forward/backward interface
│   │   ├── delta_rl_kernels.py         # Custom Triton SDDMM & CSR/CSC sparse kernels
│   │   ├── delta_rl_selection.py       # Hamilton allocation & uniform random sampling
│   │   └── projection_layout.py        # Qwen2/3 and Qwen3.5 Gated DeltaNet layouts
│   └── backends/megatron_utils/
│       ├── delta_rl.py                 # Megatron-LM LiT integration, FP8 base & checkpoints
│       ├── delta_rl_kl.py              # Optional realized-KL / JVP step control
│       └── lora.py                     # Matched LoRA baseline implementation
├── slime_plugins/
│   ├── sglang_delta_rl.py              # Unmerged SGLang sparse-adapter rollout plugin
│   └── sglang_lora.py                  # Unmerged SGLang LoRA rollout plugin
├── scripts/
│   ├── models/                         # Megatron model configs (Qwen3-4B/8B, Qwen3.5-9B, ...)
│   └── local/
│       ├── install_native.sh           # Environment installer (PyTorch, TE, Apex, memory saver)
│       ├── patches/                    # Pinned Megatron-LM & SGLang patches + manifest
│       ├── trace_pipeline/             # TRACE sequential, merging, general/safety & SimpleQA
│       ├── continual/                  # TRACE data prep, sequential runner & scoring tools
│       ├── scale_study/                # GRPO & DAPO RL launchers across model scales
│       ├── fp8_study/                  # Single-GPU 24GB RTX 4090D FP8/W8A16 RL scripts
│       ├── math_eval/                  # 6-benchmark mathematical reasoning evaluation
│       ├── general_eval/               # IFEval, HumanEval, MMLU & safety evaluation
│       └── analysis_suite/             # Parameter-budget scaling & update-geometry analysis
└── tests/
    ├── test_delta_rl.py                # Core LiT operator & autograd tests
    ├── test_delta_rl_sparse_adapter.py # Unmerged sparse adapter & SGLang parity tests
    ├── test_delta_rl_merged.py         # Merged execution & gradient backend tests
    ├── test_delta_selection.py         # Seed & coordinate-selection determinism tests
    └── test_projection_layout.py       # Qwen2/3 & Qwen3.5 projection mapping tests
```

---

## Environment Setup

### System Requirements

| Component | Recommendation |
| --- | --- |
| Python | 3.12 |
| GPU | NVIDIA GPU (80GB+ GPUs for multi-GPU runs; single 24GB RTX 4090D for 4B low-memory RL) |
| CUDA / PyTorch | CUDA 12.9, PyTorch `2.11.0+cu129`, Transformer Engine `2.16.1` |
| Package manager | `uv` |

The training pipelines are built for BF16/FP8 GPU runs using Megatron-LM, SGLang, and Triton kernels. CPU-only execution is supported for unit tests only.

### Installation

Clone the repository, install the core dependencies, and apply the pinned patches for `Megatron-LM` and `sglang`:

```bash
git clone https://github.com/declare-lab/LiT.git
cd LiT

# 1. Create virtual environment and install core packages
uv venv --python 3.12 .venv
bash scripts/local/install_native.sh
uv pip install --python .venv/bin/python -e .

# 2. Clone and patch pinned Megatron-LM and SGLang
mkdir -p third_party
git clone https://github.com/NVIDIA/Megatron-LM.git third_party/Megatron-LM
git -C third_party/Megatron-LM checkout 1dcf0dafa884ad52ffb243625717a3471643e087
git -C third_party/Megatron-LM apply ../../scripts/local/patches/Megatron-LM.patch

git clone https://github.com/sgl-project/sglang.git third_party/sglang
git -C third_party/sglang checkout 0b3bb0cbe31873994c9f989fddfe2f87ca839fdd
git -C third_party/sglang apply ../../scripts/local/patches/sglang.patch
```

Activate the environment:

```bash
source .venv/bin/activate
```

Exact package versions and patch SHA-256 checksums are recorded in [scripts/local/environment-lora.lock.txt](scripts/local/environment-lora.lock.txt) and [scripts/local/patches/manifest.json](scripts/local/patches/manifest.json).

### Verify The Environment

Run a quick import check:

```bash
python - <<'PY'
import torch, triton, transformer_engine, sglang
print("torch:", torch.__version__, "cuda:", torch.cuda.is_available())
print("triton:", triton.__version__)
print("transformer_engine:", transformer_engine.__version__)
PY
```

Then run the LiT unit tests:

```bash
PYTHONPATH=. python -m pytest -q \
  tests/test_delta_selection.py \
  tests/test_projection_layout.py \
  tests/test_delta_rl.py \
  tests/test_delta_rl_sparse_adapter.py \
  tests/test_delta_rl_merged.py
```

---

## Path Configuration

Scripts expect local models, prepared datasets, and run artifacts under the repository root:

```text
model/     # Base HuggingFace checkpoints (Qwen3-4B-Base, Qwen3-8B-Base, Qwen3.5-9B-Base)
data/      # Prepared TRACE, SimpleQA, and OpenThoughts Math datasets
runs/      # Training logs, checkpoints, and evaluation outputs (git-ignored)
```

> [!TIP]
> A few helper scripts under `scripts/local/` contain cluster-specific defaults (for example, `SCORE_PY` / `EVAL_PY` virtual environments for external TRACE or safety evaluators, or `CUDA_HOME`). Override them via environment variables or update `scripts/local/trace_pipeline/common.py` before launching full evaluation suites on a new machine.

---

## Using LiT

Enable LiT on any slime Megatron training command via the `--delta-rl-*` flags:

| Flag | Default | Description |
| --- | --- | --- |
| `--delta-rl-density` | `0.0` | Sampling density $\rho \in (0, 1)$ over targeted linear projections (`0` disables LiT). |
| `--delta-rl-selection` | `random` | Coordinate selection rule: `random` (LiT default), `magnitude`, `wanda`, or `fish` (FISH Mask). |
| `--delta-rl-random-seed` | `0` | Deterministic CPU seed controlling sparse coordinate selection. |
| `--delta-rl-execution` | `adapter` | `adapter` (FP32 sparse values + unmerged SGLang rollout) or `merged` (in-place `bf16(W0 + v)`). |
| `--delta-rl-backend` | `compact-h2` | Custom Triton SDDMM gradient kernel (`compact-h2`) or chunked `dense-gather`. |
| `--delta-rl-target-modules` | all linear projections | Attention/MLP projections (automatically includes Gated DeltaNet on Qwen3.5). |
| `--delta-rl-layers` | all | Optional subset of decoder layers (e.g., `10-23` or `0-23,32-35`). |
| `--delta-rl-fp8-base` | `False` | Store frozen base weights in blockwise FP8 (enables W8A16 on 24GB RTX 4090D). |
| `--delta-rl-output-chunk-size` | `0` | Project hidden states to vocabulary in chunks of $N$ tokens to avoid `[T, V]` logits. |

---

## Training

### 1. Continual Learning (TRACE Sequential, Merging & SimpleQA)

Prepare the TRACE datasets:

```bash
python scripts/local/continual/prepare_trace.py
```

Run an 8-task sequential TRACE sequence on a single GPU (`FIXED=1` reuses the same sparse coordinate set across all tasks; set `DENSITY` to match LoRA `r=1` exactly):

```bash
# Usage: trace_rounds.sh MODEL MODE LR GPU LANE
# MODEL: base (Qwen3-4B-Base) | qwen3-8b-base | qwen3.5-9b-base
# MODE:  delta (LiT) | lora | full
# Exact LoRA r=1 matched densities:
#   Qwen3-4B-Base:   DENSITY=0.0005681818181818182   (2,064,384 params)
#   Qwen3-8B-Base:   DENSITY=0.00039274796195652175  (2,727,936 params)
#   Qwen3.5-9B-Base: DENSITY=0.0003909654203925432   (2,704,896 params)
FIXED=1 DENSITY=0.00039274796195652175 \
  bash scripts/local/continual/trace_rounds.sh qwen3-8b-base delta 1e-3 0 0
```

Run the full multi-GPU TRACE paper pipeline (automatically matches LoRA `r=1` parameter counts and runs sequential learning, independent training & direct merging, IFEval/HumanEval/AdvBench/HarmBench, and SimpleQA factual retention):

```bash
python -m scripts.local.trace_pipeline.prepare runs/trace-pipeline
python -m scripts.local.trace_pipeline.queue runs/trace-pipeline
```

### 2. Reinforcement Learning (GRPO & DAPO)

Prepare the OpenThoughts Math dataset:

```bash
python scripts/local/prepare_openthoughts.py
```

Launch RL matching the paper's Table 4 setup (100 optimizer steps, 16,384 max rollout length, `lr=2e-4` for LiT/LoRA `r=16`, `lr=2e-6` for Full FT):

```bash
# Usage: run.sh GPUS LANE MODEL METHOD ALGO
# MODEL:  qwen3-4b | qwen3-8b | qwen3.5-9b
# METHOD: delta-r16match (LiT) | lora-r16 | full
# ALGO:   grpo | dapo

# LiT / LoRA r=16 under GRPO (lr=2e-4)
NOKL=1 LR_SET=2e-4 CSEED=1 \
  bash scripts/local/scale_study/run.sh 0,1,2,3 0 qwen3.5-9b delta-r16match grpo

# LiT / LoRA r=16 under DAPO (lr=2e-4, soft overlong buffer 0.2)
NOKL=1 LR_SET=2e-4 CSEED=1 DAPO_OVERLONG_BUFFER_FRACTION=0.2 \
  bash scripts/local/scale_study/run.sh 0,1,2,3 0 qwen3.5-9b delta-r16match dapo

# Full fine-tuning baseline under DAPO (lr=2e-6; omit DAPO_OVERLONG_BUFFER_FRACTION for grpo)
NOKL=1 LR_SET=2e-6 DAPO_OVERLONG_BUFFER_FRACTION=0.2 \
  bash scripts/local/scale_study/run.sh 0,1,2,3 0 qwen3.5-9b full dapo
```

### 3. Single-GPU 24GB RTX 4090D RL

Convert the base model to blockwise FP8 for SGLang rollout, then train Qwen3-4B with LiT (`ρ = 0.05%` / ~1.82M trainable parameters, W8A16 FP8 base storage, chunked output log-probs, trainer offloading, 8,192 max rollout length, ~20.8 GiB peak VRAM):

```bash
# 1. Convert base weights to 128x128 blockwise FP8 for rollout
python tools/convert_hf_to_fp8.py \
  --model-dir model/Qwen3-4B-Base \
  --save-dir model/Qwen3-4B-Base-FP8 \
  --strategy block --block-size 128 128

# 2. Run on a single 24GB GPU (GPU 0)
bash scripts/local/fp8_study/w8a16_1gpu_8k.sh 0
```

---

## Evaluation

The repository includes evaluation pipelines covering all benchmarks in the paper:

| Benchmark Suite | Metrics | Entry |
| --- | --- | --- |
| **TRACE (8 tasks)** | Per-task scores, OP, BWT, NLL | `scripts/local/continual/generate.py`, `scripts/local/continual/score_trace.py` |
| **General Capabilities** | IFEval (prompt-strict), HumanEval (pass@1) | `scripts/local/trace_pipeline/general_generate.py`, `general_score.py` |
| **Safety Preservation** | AdvBench & HarmBench unsafe / refusal rates (`Qwen3Guard-Gen-8B`) | `scripts/local/trace_pipeline/general_score.py` |
| **Factual Retention** | SimpleQA memorized accuracy under TRACE training | `scripts/local/trace_pipeline/forget_evaluate.py` |
| **Math Reasoning (6 benchmarks)** | MATH500, AIME25, AMC23, Minerva, OlympiadBench, College Math | `scripts/local/math_eval/eval_ckpt.sh` |
| **Update Geometry & Budget Scaling** | Stable rank, spectral norm, activation perturbation, prefix KL | `scripts/local/analysis_suite/geometry.py`, `budget_report.py` |

Evaluate a trained RL checkpoint across all 6 mathematical reasoning benchmarks:

```bash
bash scripts/local/math_eval/eval_ckpt.sh 0,1,2,3 0 scale-qwen3.5-9b-delta-r16match-dapo-cs1-nokl-lr2e-4
```

Score a completed TRACE run directory:

```bash
python scripts/local/continual/score_trace.py runs/<RUN_NAME>/eval
```

---

## Citation

If you find **LiT** useful in your research, please kindly cite as:

```bibtex
@misc{lei2026litefficienttrainingcontinual,
      title={LiT: Towards Efficient Training for Continual Learning Intelligence}, 
      author={Jingdi Lei and Di Zhang and Zhanqiu Zhang and Yiwen Guo and Soujanya Poria},
      year={2026},
      eprint={2611.41224},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2611.41224}, 
}
```

## Acknowledgements

This codebase builds upon [THUDM/slime](https://github.com/THUDM/slime), [NVIDIA/Megatron-LM](https://github.com/NVIDIA/Megatron-LM), and [SGLang](https://github.com/sgl-project/sglang).

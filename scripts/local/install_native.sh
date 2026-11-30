#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export PATH="$PWD/.venv/bin:/root/.local/bin:$PATH"
export CUDA_HOME=/usr/local/cuda-12.9
export MAX_JOBS=24
export NVTE_CUDA_ARCHS=90
export TMS_CUDA_MAJOR=12
uv pip install --python .venv/bin/python --no-build-isolation 'transformer_engine[pytorch,core_cu12]==2.16.1'
uv pip install --python .venv/bin/python --no-build-isolation 'git+https://github.com/zhuzilin/torch_memory_saver.git@8d30c59ca12a68d9deccbc9c6599076a1218cbc5'
uv pip install --python .venv/bin/python tensorstore nvtx 'nvidia-modelopt==0.37.0' 'torch==2.11.0+cu129' 'numpy==1.26.4' 'scipy==1.17.1' 'nvidia-cudnn-cu12==9.16.0.29' 'setuptools<80' --extra-index-url https://download.pytorch.org/whl/cu129 --index-strategy unsafe-best-match
uv pip uninstall --python .venv/bin/python transformer-engine-cu13
uv pip install --python .venv/bin/python --no-deps --reinstall 'transformer-engine-cu12==2.16.1'
TORCH_CUDA_ARCH_LIST=9.0 NVCC_APPEND_FLAGS='--threads 4' \
  uv pip install --python .venv/bin/python --no-build-isolation --no-deps \
  --config-settings='--build-option=--cpp_ext --cuda_ext --parallel 8' \
  'git+https://github.com/NVIDIA/apex.git@10417aceddd7d5d05d7cbf7b0fc2daad1105f8b4'

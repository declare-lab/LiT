#!/usr/bin/env bash
# Sets up the Qwen2.5-Math official grader (evaluation/grader.py + parser.py + its bundled latex2sympy) in its own venv,
# for offline re-grading of saved math-4 responses. Nothing here touches the slime .venv.
set -euo pipefail
Q="${GRADER_ENV:-$(cd "$(dirname "$0")/../../.." && pwd)/envs/qwen25math-grader}"
mkdir -p $Q && cd $Q
[[ -d repo ]] || git clone -q --depth 1 --filter=blob:none --sparse https://github.com/QwenLM/Qwen2.5-Math.git repo
(cd repo && git sparse-checkout set evaluation/latex2sympy && git checkout -q)
cp repo/evaluation/grader.py repo/evaluation/parser.py repo/evaluation/utils.py repo/evaluation/ 2>/dev/null || true
[[ -f repo/evaluation/grader.py ]] || cp src/grader.py src/parser.py src/utils.py repo/evaluation/
uv venv -q -p 3.12 venv
uv pip install -q -p venv/bin/python "sympy==1.12" "antlr4-python3-runtime==4.11.1" word2number Pebble timeout-decorator regex
uv pip install -q -p venv/bin/python -e repo/evaluation/latex2sympy
venv/bin/python -c "import sys; sys.path.insert(0, 'repo/evaluation'); from grader import math_equal; print('ok', math_equal('-4n+10', '10-4 n'), math_equal('6460', '6455'))"

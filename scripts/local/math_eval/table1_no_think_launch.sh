#!/usr/bin/env bash
# Environment and checkpoint arguments are prepared by table1_no_think_queue.py.
set -euo pipefail
cd "$(dirname "$0")/../../.."
# Keep the established Slime weight loading, native LoRA / Delta inference, and
# rule grader. Only replace the entry point with the evaluation-only driver.
exec bash -c '
    exec() {
        shift 2
        command exec python -m scripts.local.math_eval.table1_no_think_eval "$@"
    }
    source scripts/local/run_qwen3_4b_default.sh "$@"
' scripts/local/run_qwen3_4b_default.sh "$@"

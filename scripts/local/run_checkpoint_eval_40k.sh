#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
export SLIME_EVAL_RESPONSE_LIMIT=40000
unset SLIME_EVAL_TRUNCATED_SOURCE
exec bash scripts/local/run_checkpoint_eval_32k.sh \
  --eval-config "$PWD/scripts/local/eval_40k.yaml" --sglang-context-length 40960 "$@"

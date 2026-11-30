#!/usr/bin/env bash
# Coordinate-seed replicates of scale-qwen3-4b-delta-0.05-grpo (coordinate seed 0): seeds 1-6, two 4-GPU lanes.
cd "$(dirname "$0")/../../.."
lane() { local gpus=$1 ln=$2; shift 2; for s in "$@"; do CSEED=$s bash scripts/local/scale_study/run.sh $gpus $ln qwen3-4b delta-0.05 grpo; done; }
lane 0,1,2,3 31 1 3 5 &
lane 4,5,6,7 32 2 4 6 &
wait

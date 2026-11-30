#!/usr/bin/env bash
# Usage: mem_sampler.sh GPU   (prints per-process device memory of GPU every 5 s)
while true; do echo "$(date +%T) $(nvidia-smi -i ${1:-0} --query-compute-apps=pid,used_memory --format=csv,noheader | tr '\n' ' ')"; sleep 5; done

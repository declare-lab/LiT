"""Summarize profiler CUDA kernels by their CPU launch ancestry (no double counting)."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path


def summarize(path):
    events = json.loads(path.read_text())["traceEvents"]
    threads = defaultdict(list)
    cpu = {}
    parents = {}
    for e in events:
        if e.get("ph") == "X" and e.get("cat") in ("cpu_op", "user_annotation"):
            threads[e["tid"]].append(e)
    for items in threads.values():
        stack = []
        for e in sorted(items, key=lambda e: (e["ts"], -e["dur"])):
            while stack and stack[-1]["ts"] + stack[-1]["dur"] <= e["ts"]:
                stack.pop()
            ident = e.get("args", {}).get("External id")
            if ident is not None:
                cpu[ident] = e
                if stack:
                    parents[ident] = stack[-1].get("args", {}).get("External id")
            stack.append(e)
    durations = Counter()
    counts = Counter()
    names = Counter()
    for e in events:
        if e.get("cat") != "kernel":
            continue
        ident = e.get("args", {}).get("External id")
        chain = []
        seen = set()
        while ident in cpu and ident not in seen:
            seen.add(ident)
            chain.append(cpu[ident])
            ident = parents.get(ident)
        label = "other"
        for c in chain:
            name = c["name"]
            if "flash_attn" in name:
                label = "attention_backward" if "backward" in name else "attention_forward"
                break
            if name in ("_Linear", "_LayerNormLinear", "_LinearBackward", "_LayerNormLinearBackward"):
                label = "TE_linear_backward" if "Backward" in name else "TE_linear_forward"
                break
            if name == "aten::mm" and any(
                16 in shape for shape in c.get("args", {}).get("Input Dims", []) if isinstance(shape, list)
            ):
                label = "rank16_lora_mm"
                break
            if name.startswith("LinearWith"):
                label = "output_head_backward" if "Backward" in name else "output_head_forward"
                break
            if name in ("aten::add", "aten::add_", "aten::cat", "aten::copy_", "aten::mul", "aten::mul_"):
                label = name
                break
        durations[label] += e["dur"] / 1000
        counts[label] += 1
        names[e["name"]] += e["dur"] / 1000
    cpu_counts = Counter(e["name"] for e in cpu.values())
    return {
        "trace": str(path),
        "cuda_kernel_total_ms": sum(durations.values()),
        "kernel_count": sum(counts.values()),
        "cuda_ms_by_launch_ancestry": dict(durations.most_common()),
        "kernel_count_by_launch_ancestry": dict(counts),
        "top_kernels_ms": dict(names.most_common(15)),
        "selected_cpu_op_counts": {
            k: cpu_counts[k]
            for k in [
                "aten::mm",
                "aten::add",
                "aten::cat",
                "aten::copy_",
                "_LinearBackward",
                "_LayerNormLinearBackward",
                "CheckpointFunction",
                "CheckpointFunctionBackward",
            ]
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    results = [summarize(p) for p in options.traces]
    options.output.write_text(json.dumps(results, indent=2) + "\n")
    print(json.dumps(results, indent=2))

"""Reproduce first-round scatter versus unpacked assembly on identical BF16 inputs."""

import argparse
import json
import statistics
from argparse import Namespace
from pathlib import Path

import torch

from slime.backends.megatron_utils.lora import TARGETS, CanonicalLoRA, _specs


def legacy(adapter, x):
    result = x.new_zeros((*x.shape[:-1], adapter.out_features))
    for target, branch in adapter.adapters.items():
        value = torch.nn.functional.linear(torch.nn.functional.linear(x, branch.A), branch.B) * branch.scale
        result = result.index_add(-1, getattr(adapter, f"indices_{target}"), value)
    return result


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokens", type=int, default=8192)
    parser.add_argument("--compiled", action="store_true")
    options = parser.parse_args()
    options.output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    args = Namespace(
        lora_rank=16,
        lora_alpha=32,
        lora_target_modules=TARGETS,
        hidden_size=2560,
        kv_channels=128,
        num_attention_heads=32,
        num_query_groups=8,
        ffn_hidden_size=9728,
        lora_resolved_ranks={f"model.layers.0.{'self_attn' if t in TARGETS[:4] else 'mlp'}.{t}": 16 for t in TARGETS},
    )
    records = []
    compiled = torch.compile(CanonicalLoRA.forward, dynamic=True, fullgraph=True) if options.compiled else None
    for kind, n_in, n_out in (
        ("self_attention.linear_qkv", 2560, 6144),
        ("self_attention.linear_proj", 4096, 2560),
        ("mlp.linear_fc1", 2560, 19456),
        ("mlp.linear_fc2", 9728, 2560),
    ):
        adapter = CanonicalLoRA(
            n_in, n_out, _specs(args, "decoder.layers.0." + kind), device="cuda", dtype=torch.bfloat16
        )
        for branch in adapter.adapters.values():
            torch.nn.init.normal_(branch.B, std=0.01)
        x = torch.randn(options.tokens, 1, n_in, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(options.tokens, 1, n_out, device="cuda", dtype=torch.bfloat16)
        snapshots = {}
        for mode in ("legacy", "current", "compiled") if options.compiled else ("legacy", "current"):

            def iteration():
                adapter.zero_grad(set_to_none=True)
                x.grad = None
                y = (
                    legacy(adapter, x)
                    if mode == "legacy"
                    else compiled(adapter, x) if mode == "compiled" else adapter.unpacked_forward(x)
                )
                y.backward(dy)
                return y

            for _ in range(3):
                iteration()
            torch.cuda.synchronize()
            times = []
            for _ in range(10):
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                y = iteration()
                end.record()
                end.synchronize()
                times.append(start.elapsed_time(end))
            snapshots[mode] = [y.detach().clone(), x.grad.detach().clone()] + [
                p.grad.detach().clone() for p in adapter.parameters()
            ]
            with torch.profiler.profile(
                activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
            ) as prof:
                iteration()
                torch.cuda.synchronize()
            (options.output / f"{kind}-{mode}.txt").write_text(
                prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=25)
            )
            record = dict(kind=kind, mode=mode, fwd_bwd_ms=statistics.median(times))
            records.append(record)
            print(json.dumps(record), flush=True)
        for mode in snapshots:
            for old, new in zip(snapshots["legacy"], snapshots[mode], strict=True):
                torch.testing.assert_close(old, new, rtol=0, atol=0)
        snapshots = adapter = x = dy = y = None  # free before the next projection's tensors
    (options.output / "results.json").write_text(
        json.dumps(
            {
                "gpu": torch.cuda.get_device_name(),
                "tokens": options.tokens,
                "rank": 16,
                "alpha": 32,
                "dtype": "bfloat16",
                "output_and_gradients_exact": True,
                "measurements": records,
            },
            indent=2,
        )
        + "\n"
    )


if __name__ == "__main__":
    main()

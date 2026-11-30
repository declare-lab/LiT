"""Compare independent and packed LoRA projections, including BF16 error against FP32."""

import argparse
import copy
import json
import statistics
from argparse import Namespace
from pathlib import Path

import torch

from slime.backends.megatron_utils.lora import TARGETS, CanonicalLoRA, _specs

EAGER_FORWARD = CanonicalLoRA.unpacked_forward


def packed(adapter, x):
    return adapter.packed_forward(x)


def main():
    p = argparse.ArgumentParser(__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    cfg = Namespace(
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
    for kind, ni, no in [("self_attention.linear_qkv", 2560, 6144), ("mlp.linear_fc1", 2560, 19456)]:
        adapter = CanonicalLoRA(ni, no, _specs(cfg, "decoder.layers.0." + kind), device="cuda", dtype=torch.bfloat16)
        for branch in adapter.adapters.values():
            torch.nn.init.normal_(branch.B, std=0.01)
        x = torch.randn(6528, 1, ni, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        dy = torch.randn(6528, 1, no, device="cuda", dtype=torch.bfloat16)
        ref_adapter = copy.deepcopy(adapter).float()
        xr = x.detach().float().requires_grad_()
        yr = ref_adapter(xr)
        refs = [yr.detach(), *torch.autograd.grad(yr, (xr, *ref_adapter.parameters()), dy.float())]
        row = {"projection": kind}
        for mode, fn in [("eager", EAGER_FORWARD), ("packed", packed)]:

            def iteration():
                adapter.zero_grad(set_to_none=True)
                x.grad = None
                y = fn(adapter, x)
                y.backward(dy)
                return y

            for _ in range(3):
                iteration()
            torch.cuda.synchronize()
            times = []
            for _ in range(12):
                s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                s.record()
                y = iteration()
                e.record()
                e.synchronize()
                times.append(s.elapsed_time(e))
            vals = [y.detach(), x.grad, *[v.grad for v in adapter.parameters()]]
            errors = [float((v.float() - r).norm() / r.norm()) for v, r in zip(vals, refs, strict=True)]
            assert max(errors) < 0.01, (mode, errors)
            row[mode] = {"median_fwd_bwd_ms": statistics.median(times), "relative_l2_errors_vs_fp32": errors}
        records.append(row)
        print(json.dumps(row), flush=True)
    args.output.write_text(json.dumps(records, indent=2) + "\n")


if __name__ == "__main__":
    main()

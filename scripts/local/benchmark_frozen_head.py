"""Reproduce frozen MCore head BMM regression with the actual autograd Function."""

import json
import statistics
from pathlib import Path

import torch
from megatron.core.tensor_parallel.layers import LinearWithFrozenWeight

from slime.backends.megatron_utils.lora import _flattened_frozen_output_forward


class Head:
    def _forward_impl(self, input, weight):
        return LinearWithFrozenWeight.apply(input, weight, None, False, None)


def main():
    torch.set_num_threads(4)
    torch.manual_seed(42)
    out = Path("runs/lora-validation/performance-frozen-head")
    out.mkdir(parents=True, exist_ok=True)
    x = torch.randn(6528, 1, 2560, dtype=torch.bfloat16, device="cuda", requires_grad=True)
    weight = torch.randn(151936, 2560, dtype=torch.bfloat16, device="cuda") * 0.02
    # Strided gradient matches the problematic matmul dispatch; no weight grads.
    dy = torch.randn(151936, 1, 6528, dtype=torch.bfloat16, device="cuda").permute(2, 1, 0)
    results, outputs = [], {}
    for mode in ("legacy", "fixed"):

        def iteration():
            x.grad = None
            y = (
                Head()._forward_impl(x, weight)
                if mode == "legacy"
                else _flattened_frozen_output_forward(Head(), x, weight)
            )
            y.backward(dy)
            return y

        iteration()
        torch.cuda.synchronize()
        times = []
        for _ in range(5):
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            y = iteration()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
        outputs[mode] = (y.detach().clone(), x.grad.detach().clone())
        results.append({"mode": mode, "median_fwd_bwd_ms": statistics.median(times)})
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
        ) as prof:
            iteration()
            torch.cuda.synchronize()
        (out / f"{mode}.txt").write_text(prof.key_averages().table(sort_by="self_cuda_time_total", row_limit=20))
    torch.testing.assert_close(outputs["legacy"][0], outputs["fixed"][0], rtol=0, atol=0)
    a, b = outputs["legacy"][1].float(), outputs["fixed"][1].float()
    torch.testing.assert_close(a, b, rtol=0.02, atol=0.02)
    report = {
        "measurements": results,
        "output_exact": True,
        "weight_gradient": weight.grad,
        "input_gradient_max_abs_difference": (a - b).abs().max().item(),
        "input_gradient_relative_l2_difference": ((a - b).norm() / a.norm()).item(),
        "gradient_check_tolerance": {"rtol": 0.02, "atol": 0.02},
        "condition": "Shared GPU; BF16, actual MCore frozen autograd, long strided gradient",
        "input_shape": list(x.shape),
        "gradient_stride": list(dy.stride()),
    }
    (out / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    main()

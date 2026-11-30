"""Alternating production loss-operator benchmark; does not change a training run."""

import argparse
import json
import statistics
from pathlib import Path

import torch

from slime.utils.ppo_utils import calculate_log_probs_and_entropy, calculate_topk_log_probs
from slime.utils.score_centering import score_centering_correction
from slime.utils.selected_log_probs import selected_log_probs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tokens", type=int, default=2048)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(42)
    z = torch.randn(args.tokens, 151936, device="cuda", requires_grad=True)
    ids = torch.randint(151936, (args.tokens, 128), device="cuda")
    targets = ids[:, 0].clone()
    selected = torch.cat([targets[:, None], ids], -1)
    q = torch.full((args.tokens, 128), -8.0, device="cuda")
    adv = torch.randn(args.tokens, device="cuda")

    def run(mode):
        if mode == "old":
            lp, ent = calculate_log_probs_and_entropy(z, targets, None, with_entropy=True, with_entropy_grad=False)
            lp = lp.squeeze(-1)
            top = calculate_topk_log_probs(z, ids, None)
        else:
            values, ent = selected_log_probs(z, selected)
            lp, top = values[:, 0], values[:, 1:]
        sc, _, _ = score_centering_correction(top, q)
        loss = (adv * (-lp + sc)).mean()
        grad = torch.autograd.grad(loss, z)[0]
        return loss.detach(), ent.detach(), grad

    a = run("old")
    b = run("new")
    for old, new in zip(a, b, strict=True):
        torch.testing.assert_close(old, new, atol=3e-6, rtol=2e-5)
    del a, b
    for _ in range(3):
        for mode in ["old", "new"]:
            run(mode)
    times = {"old": [], "new": []}
    for i in range(12):
        for mode in ["old", "new"] if i % 2 == 0 else ["new", "old"]:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            result = run(mode)
            end.record()
            end.synchronize()
            times[mode].append(start.elapsed_time(end))
            del result
    report = {
        "tokens": args.tokens,
        "vocab": 151936,
        "topk": 128,
        "shared_gpu": True,
        "ms": times,
        "median_ms": {k: statistics.median(v) for k, v in times.items()},
        "correctness": "loss, entropy and all logit gradients checked against legacy",
    }
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report))


if __name__ == "__main__":
    main()

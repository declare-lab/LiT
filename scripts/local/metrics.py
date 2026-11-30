"""Durable eval artifacts with completed-update step numbers and per-task sample counts."""

import csv
import json
import os
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path


def log_eval(rollout_id, args, data, extra_metrics):
    out = Path(os.environ["SLIME_RUN_DIR"])
    # train.py evaluates id=0 before training; periodic evaluations use zero-based id=99,199,...
    step = 0 if rollout_id == 0 and not args.skip_eval_before_train else rollout_id + 1
    summary = {"step": step, "rollout_id": rollout_id, "utc": datetime.now(timezone.utc).isoformat()}
    limits = {cfg.name: getattr(cfg, "max_response_len", 16384) for cfg in args.eval_datasets}
    # A single shared limit keeps the legacy scalar field; per-task limits are recorded per task.
    response_limit = next(iter(limits.values())) if len(set(limits.values())) == 1 else None
    summary["max_response_len"] = response_limit if response_limit is not None else limits
    summary["evaluation_kind"] = "full"
    if getattr(args, "lora_rank", 0):
        summary["training_mode"] = "lora"
        summary["lora_rank"] = args.lora_rank
    elif getattr(args, "delta_rl_density", 0):
        summary["training_mode"] = "delta-rl"
        summary["delta_rl_density"] = args.delta_rl_density
        summary["delta_rl_selection"] = getattr(args, "delta_rl_selection", "magnitude")
    for cfg in args.eval_datasets:
        result = data[cfg.name]
        samples = result["samples"]
        rewards = [float(r) for r in result["rewards"]]
        n = cfg.n_samples_per_eval_prompt
        assert len(samples) == len(rewards) and len(samples) % n == 0
        expected = sum(1 for line in open(cfg.path) if line.strip())
        assert len(samples) == expected * n, (cfg.name, len(samples), expected * n)
        groups = defaultdict(list)
        path = out / "eval" / f"step-{step:04d}-{cfg.name}.jsonl"
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("w") as stream:
            for sample, reward in zip(samples, rewards, strict=True):
                groups[sample.index // n].append(reward)
                stream.write(
                    json.dumps(
                        {
                            "step": step,
                            "index": sample.index,
                            "problem_index": sample.index // n,
                            "prompt": sample.prompt,
                            "response": sample.response,
                            "label": sample.label,
                            "reward": reward,
                            "response_length": sample.response_length,
                            "status": sample.status.name,
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
        assert all(len(v) == n for v in groups.values())
        summary[cfg.name] = {
            "problems": expected,
            "samples_per_problem": n,
            "samples": len(samples),
            "max_response_len": limits[cfg.name],
            "accuracy": sum(rewards) / len(rewards),
            f"pass@{n}": sum(any(v) for v in groups.values()) / len(groups),
            "truncated_ratio": sum(result["truncated"]) / len(samples),
            "mean_response_tokens": sum(s.response_length for s in samples) / len(samples),
        }
    with (out / "eval_metrics.jsonl").open("a") as stream:
        stream.write(json.dumps(summary) + "\n")
    # Regenerate the compact table, replacing duplicate step records after a resume.
    records = {row["step"]: row for row in map(json.loads, (out / "eval_metrics.jsonl").read_text().splitlines())}
    names = [cfg.name for cfg in args.eval_datasets]
    with (out / "eval_results.csv").open("w") as stream:
        writer = csv.writer(stream)
        header = ["step"]
        for name in names:
            n = summary[name]["samples_per_problem"]
            header += [f"{name}_accuracy"] + ([f"{name}_pass_at_{n}"] if n > 1 else []) + [f"{name}_truncated_ratio"]
        writer.writerow(header)
        for key in sorted(records):
            row, values = records[key], [key]
            for name in names:
                n = summary[name]["samples_per_problem"]
                values += (
                    [row[name]["accuracy"]]
                    + ([row[name][f"pass@{n}"]] if n > 1 else [])
                    + [row[name]["truncated_ratio"]]
                )
            writer.writerow(values)
    mode = f"LoRA rank {args.lora_rank} · " if getattr(args, "lora_rank", 0) else ""
    if getattr(args, "delta_rl_density", 0):
        mode = f"delta-rl {getattr(args, 'delta_rl_selection', 'magnitude')} density {args.delta_rl_density} · "
    lines = [
        f"Qwen3-4B · {mode}GRPO advantages + native Score Centering · BF16/BF16",
        "",
        "Evaluation response limit: " + ", ".join(f"{k} {v}" for k, v in limits.items()) + " tokens; full evaluation.",
        "",
        "Multi-sample tasks report mean accuracy over all samples and pass@n separately.",
        "",
    ]
    columns = []
    for name in names:
        n = summary[name]["samples_per_problem"]
        columns += [(name, "accuracy", f"{name} accuracy (n={n})")] + (
            [(name, f"pass@{n}", f"{name} pass@{n}")] if n > 1 else []
        )
    lines += ["| Completed step | " + " | ".join(c[2] for c in columns) + " |", "|---:|" + "---:|" * len(columns)]
    for key in sorted(records):
        row = records[key]
        lines.append(f"| {key} | " + " | ".join(f"{row[a][b]:.2%}" for a, b, _ in columns) + " |")
    (out / "eval_results.md").write_text("\n".join(lines) + "\n")
    if getattr(args, "use_wandb", False):
        import wandb

        # Native eval/step is zero-based; expose completed updates explicitly.
        wandb.define_metric("benchmark/completed_updates")
        wandb.define_metric("benchmark/*", step_metric="benchmark/completed_updates")
        values = {"benchmark/completed_updates": step}
        for name in names:
            values.update({f"benchmark/{name}/{key}": value for key, value in summary[name].items()})
        reference_step = 100 if getattr(args, "num_rollout", 300) == 100 else 300
        values.update({f"benchmark/{k}/max_response_len": v for k, v in limits.items()})
        reference = None
        if response_limit == 16384:
            reference = (0.918, 314 / 480) if reference_step == 100 else (0.932, 326 / 480)
        elif response_limit == 40000 and reference_step == 100:
            path = Path(__file__).resolve().parents[2] / "runs/qwen3-4b-step100-eval40k/full-lr1e-6/eval_metrics.jsonl"
            if path.exists():
                for record in map(json.loads, path.read_text().splitlines()):
                    if (
                        record["step"] == 100
                        and record.get("max_response_len") == 40000
                        and record.get("evaluation_kind") == "full"
                    ):
                        reference = (record["math500"]["accuracy"], record["aime2024"]["accuracy"])
        if reference is not None and "aime2024" in summary:
            values["benchmark/full_reference_step"] = reference_step
            values[f"benchmark/math500_vs_full{reference_step}_pp"] = 100 * (
                summary["math500"]["accuracy"] - reference[0]
            )
            values[f"benchmark/aime2024_vs_full{reference_step}_pp"] = 100 * (
                summary["aime2024"]["accuracy"] - reference[1]
            )
        wandb.log(values)
    print("SAVED_EVAL " + json.dumps(summary), flush=True)
    return False

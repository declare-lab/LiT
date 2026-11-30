"""Two Qwen3-4B GRPO updates, native checkpoint, restart, third update and eval."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "runs/delta-rl-validation/smoke")
    parser.add_argument("--resume-only", action="store_true")
    parser.add_argument("--selection", choices=("magnitude", "wanda", "bandit"), default="magnitude")
    parser.add_argument("--wanda-stats", type=Path)
    parser.add_argument("--density", type=float, default=0.003)
    options = parser.parse_args()
    out = options.output.resolve()
    out.mkdir(parents=True, exist_ok=True)
    if (out / "checkpoints/latest_checkpointed_iteration.txt").exists() and not options.resume_only:
        raise RuntimeError("Existing validation checkpoint; use --resume-only or a new --output")
    fixtures = out / "fixtures"
    fixtures.mkdir(exist_ok=True)
    datasets = []
    for name, source, samples in (
        ("math500", "data/MATH-500/math-500.jsonl", 1),
        ("aime2024", "data/aime-2024/aime-2024.jsonl", 16),
    ):
        path = fixtures / f"{name}.jsonl"
        path.write_text("".join((ROOT / source).read_text().splitlines(keepends=True)[:1]))
        datasets.append(dict(name=name, path=str(path), n_samples_per_eval_prompt=samples))
    eval_config = fixtures / "eval.json"
    eval_config.write_text(
        json.dumps(
            {
                "eval": {
                    "defaults": {
                        "rm_type": "deepscaler",
                        "custom_rm_path": "scripts.local.delta_rl_smoke.eval_reward",
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": -1,
                        "max_response_len": 64,
                        "apply_chat_template": True,
                    },
                    "datasets": datasets,
                }
            },
            indent=2,
        )
    )
    command = [
        "bash",
        "scripts/local/run_qwen3_4b_delta_rl_sc.sh",
        "--actor-num-gpus-per-node",
        "2",
        "--rollout-num-gpus-per-engine",
        "1",
        "--rollout-batch-size",
        "2",
        "--global-batch-size",
        "16",
        "--rollout-max-response-len",
        "64",
        "--max-tokens-per-gpu",
        "2048",
        "--save-interval",
        "1",
        "--eval-interval",
        "1",
        "--skip-eval-before-train",
        "--eval-config",
        str(eval_config),
        "--custom-rm-path",
        "scripts.local.delta_rl_smoke.reward",
        "--custom-megatron-before-train-step-hook-path",
        "scripts.local.delta_rl_smoke.before_train",
        "--sglang-mem-fraction-static",
        "0.2",
        "--sglang-disable-cuda-graph",
        "--sglang-max-running-requests",
        "16",
        "--sglang-context-length",
        "12288",
    ]
    env = dict(os.environ, SLIME_RUN_DIR=str(out), WANDB_MODE="disabled", RAY_ADDRESS="local")
    env["DELTA_DENSITY"] = str(options.density)
    command += ["--delta-rl-selection", options.selection]
    if options.selection == "wanda":
        if options.wanda_stats is None:
            raise ValueError("--wanda-stats is required")
        command += ["--delta-rl-wanda-stats", str(options.wanda_stats.resolve())]
    if options.selection == "bandit":
        command += ["--delta-rl-bandit-refresh", "2"]
    fresh_steps, resumed_steps = (3, 5) if options.selection == "bandit" else (2, 3)
    stages = (
        (("resume", resumed_steps),) if options.resume_only else (("fresh", fresh_steps), ("resume", resumed_steps))
    )
    record_file = out / "validation.json"
    records = json.loads(record_file.read_text()) if options.resume_only and record_file.exists() else []
    for stage, total in stages:
        args = command + ["--num-rollout", str(total)]
        args += ["--start-rollout-id", "0"] if stage == "fresh" else ["--use-checkpoint-opt-param-scheduler"]
        with (out / f"{stage}.log").open("w") as log:
            result = subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        records.append(dict(stage=stage, exit_code=result.returncode, command=args))
        record_file.write_text(json.dumps(records, indent=2) + "\n")
        if result.returncode:
            raise SystemExit(result.returncode)
    digests = set()
    rank_digests = []
    for rank in range(2):
        rows = [json.loads(line) for line in (out / f"audit-rank{rank}.jsonl").read_text().splitlines()]
        assert [r["rollout_id"] for r in rows] == list(range(resumed_steps))
        assert rows[fresh_steps]["restored_adapter_exact"]
        digests.update(r["support_sha256"] for r in rows)
        rank_digests.append([r["support_sha256"] for r in rows])
    assert rank_digests[0] == rank_digests[1], "Support differs across DP ranks"
    if options.selection == "bandit":
        assert len(digests) >= 2, "Bandit did not change support"
    else:
        assert len(digests) == 1, "Support differs across ranks or resume"
    import torch
    from safetensors.torch import load_file

    before = load_file(str(out / f"checkpoints/iter_{fresh_steps-1:07d}/delta_rl.safetensors"))
    after = load_file(str(out / f"checkpoints/iter_{resumed_steps-1:07d}/delta_rl.safetensors"))
    assert set(before) == set(after)
    assert any(
        not torch.equal(before[name], after[name]) for name in before if name.endswith(".values")
    ), "Resumed update did not change delta values"
    for name in before:
        if name.endswith("linear_indices") and options.selection != "bandit":
            assert torch.equal(before[name], after[name]), "Support changed during resumed update"
    if options.selection == "bandit":
        assert any(not torch.equal(before[n], after[n]) for n in before if n.endswith("linear_indices"))
        assert all(t.item() == 2 for n, t in after.items() if n.endswith("bandit_refresh_count"))
    (out / "passed.json").write_text(
        json.dumps(
            dict(
                passed=True,
                selection=options.selection,
                fresh_steps=fresh_steps,
                resumed_steps=resumed_steps,
                native_resume=True,
                identical_rank_support=True,
                benchmark_results=False,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        f"delta-rl {options.selection} validation passed: GRPO/SC, K-only gradients, FP32 state, native resume and eval"
    )


if __name__ == "__main__":
    main()

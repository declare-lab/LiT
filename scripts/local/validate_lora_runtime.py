"""Bounded Qwen3-4B LoRA smoke run and restart; never launches a full experiment."""

import argparse
import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/lora-validation/smoke-r64"


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--resume-only", action="store_true")
    options = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "checkpoints/latest_checkpointed_iteration.txt").exists() and not options.resume_only:
        raise RuntimeError("Validation directory already has checkpoints; use its results or archive it explicitly")
    fixtures = OUT.parent / "fixtures"
    fixtures.mkdir(exist_ok=True)
    datasets = []
    for name, source, samples in (
        ("math500", "data/MATH-500/math-500.jsonl", 1),
        ("aime2024", "data/aime-2024/aime-2024.jsonl", 16),
    ):
        path = fixtures / f"{name}.jsonl"
        path.write_text("".join((ROOT / source).read_text().splitlines(keepends=True)[:2]))
        datasets.append({"name": name, "path": str(path), "n_samples_per_eval_prompt": samples})
    eval_config = fixtures / "eval.json"
    eval_config.write_text(
        json.dumps(
            {
                "eval": {
                    "defaults": {
                        "rm_type": "deepscaler",
                        "custom_rm_path": "scripts.local.lora_smoke.eval_reward",
                        "temperature": 1.0,
                        "top_p": 1.0,
                        "top_k": -1,
                        "max_response_len": 128,
                        "apply_chat_template": True,
                    },
                    "datasets": datasets,
                }
            },
            indent=2,
        )
    )
    args = [
        "bash",
        "scripts/local/run_qwen3_4b_lora_sc.sh",
        "--actor-num-gpus-per-node",
        "2",
        "--rollout-num-gpus-per-engine",
        "1",
        "--rollout-batch-size",
        "2",
        "--global-batch-size",
        "16",
        "--rollout-max-response-len",
        "128",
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
        "scripts.local.lora_smoke.reward",
        "--custom-megatron-before-train-step-hook-path",
        "scripts.local.lora_smoke.before_train",
        "--sglang-mem-fraction-static",
        "0.2",
        "--sglang-disable-cuda-graph",
        "--sglang-max-running-requests",
        "16",
        "--sglang-context-length",
        "12288",
    ]
    env = dict(os.environ, SLIME_RUN_DIR=str(OUT), LORA_RANK="64", RAY_ADDRESS="local")
    results = json.loads((OUT / "validation.json").read_text()) if options.resume_only else []
    stages = (("resume", 3),) if options.resume_only else (("fresh", 2), ("resume", 3))
    for stage, total in stages:
        command = args + ["--num-rollout", str(total)]
        if stage == "fresh":
            command += ["--start-rollout-id", "0"]
        else:
            # We deliberately extend this bounded test from 2 to 3 rollouts.
            # Keep the saved constant-LR schedule and its consumed-sample count.
            command += ["--use-checkpoint-opt-param-scheduler"]
        log_name = f"{stage}-retry.log" if options.resume_only else f"{stage}.log"
        with (OUT / log_name).open("w") as log:
            result = subprocess.run(command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        results.append({"stage": stage, "exit_code": result.returncode, "command": command})
        (OUT / "validation.json").write_text(json.dumps(results, indent=2) + "\n")
        if result.returncode:
            raise SystemExit(result.returncode)
    for rank in range(2):
        records = [json.loads(x) for x in (OUT / f"audit-rank{rank}.jsonl").read_text().splitlines()]
        assert [r["rollout_id"] for r in records] == [0, 1, 2]
        assert records[-1]["restored_adapter_exact"]
    print("LoRA runtime validation passed: two updates, restart, third update, eval and adapter export.")


if __name__ == "__main__":
    main()

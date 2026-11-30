"""Sequential, resumable delta-rl LR sweep with progress and artifact validation."""

import argparse
import ast
import csv
import fcntl
import hashlib
import json
import math
import os
import re
import signal
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import psutil

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "scripts/local/delta_rl_sweep.json"
OUT = ROOT / "runs/qwen3-4b-delta-rl-d0.003-sc-lr-sweep"


def utc():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n")
    temporary.replace(path)


def case_dir(lr):
    return OUT / f"lr-{lr}"


def gpu_ids_for(config, lr):
    return config.get("gpu_ids_by_learning_rate", {}).get(lr, config.get("gpu_ids"))


def read_metrics(directory):
    path = directory / "eval_metrics.jsonl"
    result = {}
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue  # The writer may still be appending its last line.
            result[row["step"]] = row
    return result


def validate_evaluations(directory, steps):
    records = read_metrics(directory)
    for step in steps:
        if step not in records:
            return False, f"missing eval step {step}"
        for name, problems, samples_per_problem in (("math500", 500, 1), ("aime2024", 30, 16)):
            metrics = records[step].get(name, {})
            expected = problems * samples_per_problem
            if (metrics.get("problems"), metrics.get("samples_per_problem"), metrics.get("samples")) != (
                problems,
                samples_per_problem,
                expected,
            ):
                return False, f"wrong sample counts at step {step}/{name}"
            if not all(
                math.isfinite(metrics.get(k, float("nan")))
                for k in ("accuracy", f"pass@{samples_per_problem}", "truncated_ratio", "mean_response_tokens")
            ):
                return False, f"nonfinite metrics at step {step}/{name}"
            path = directory / "eval" / f"step-{step:04d}-{name}.jsonl"
            if not path.exists():
                return False, f"missing generations at step {step}/{name}"
            with path.open() as stream:
                count = sum(1 for line in stream if line.strip())
            if count != expected:
                return False, f"incomplete generations at step {step}/{name}"
    return True, "required evaluations present"


def validate_completion(directory, config):
    valid, reason = validate_evaluations(directory, config["eval_steps"])
    if not valid:
        return valid, reason
    checkpoint = directory / "checkpoints" / f"iter_{config['num_rollout'] - 1:07d}"
    for name in (".metadata", "common.pt", "slime_delta_rl.json", "delta_rl.safetensors"):
        if not (checkpoint / name).is_file() or (checkpoint / name).stat().st_size == 0:
            return False, f"missing final checkpoint artifact {name}"
    if not any(path.stat().st_size > 0 for path in checkpoint.glob("*.distcp")):
        return False, "missing native checkpoint shards"
    latest = directory / "checkpoints/latest_checkpointed_iteration.txt"
    if not latest.exists() or latest.read_text().strip() != str(config["num_rollout"] - 1):
        return False, "final checkpoint tracker not committed"
    if selection := config.get("selection"):
        metadata = json.loads((checkpoint / "slime_delta_rl.json").read_text())
        expected = {"wanda": "fixed-wanda", "bandit": "bandit-cauchy", "magnitude": "fixed-magnitude"}[selection]
        if metadata.get("selection") != expected or metadata.get("density") != config["density"]:
            return False, "final checkpoint selection/density mismatch"
        if selection == "wanda":
            digest = hashlib.sha256(Path(config["wanda_stats"]).read_bytes()).hexdigest()
            if metadata.get("calibration_sha256") != digest:
                return False, "final checkpoint calibration mismatch"
        if selection == "bandit":
            if (metadata.get("refresh_interval"), metadata.get("swap_fraction"), metadata.get("threshold")) != (
                config["bandit_refresh"],
                config["bandit_swap_fraction"],
                config["bandit_threshold"],
            ):
                return False, "final checkpoint Bandit settings mismatch"
            from safetensors import safe_open

            with safe_open(checkpoint / "delta_rl.safetensors", framework="pt", device="cpu") as saved:
                counts = [saved.get_tensor(k).item() for k in saved.keys() if k.endswith("bandit_refresh_count")]
                swapped = sum(saved.get_tensor(k).item() for k in saved.keys() if k.endswith("bandit_total_swapped"))
            expected_refreshes = (config["num_rollout"] - (not config.get("bandit_refresh_final", False))) // config[
                "bandit_refresh"
            ]
            if (
                not counts
                or any(n != expected_refreshes for n in counts)
                or (swapped <= 0 and not config.get("bandit_refresh_final", False))
            ):
                return False, "Bandit has no verified topology exploration"
    return True, "all required evaluations and final checkpoint present"


def parse_progress(chunk):
    """Return completed updates and fail on nonfinite trainer metrics."""
    steps = []
    for line in chunk.splitlines():
        match = re.search(r" - step (\d+): (\{.*\})", line)
        if not match:
            continue
        try:
            metrics = ast.literal_eval(match[2])
        except (ValueError, SyntaxError) as exc:
            raise RuntimeError("Unparseable or nonfinite training metrics") from exc
        if any(not math.isfinite(v) for v in metrics.values() if isinstance(v, (int, float))):
            raise RuntimeError("Nonfinite training metrics")
        steps.append(int(match[1]) + 1)
    return steps


def command_for(config, lr, directory):
    env = dict(
        os.environ,
        SLIME_RUN_DIR=str(directory),
        DELTA_DENSITY=str(config["density"]),
        DELTA_LR=lr,
        RAY_ADDRESS="local",
        TRAIN_RECOMPUTE=config["train_recompute"],
        TRAIN_OFFLOAD="false",
        ROLLOUT_GPUS_PER_ENGINE=str(config["rollout_gpus_per_engine"]),
        SGLANG_SIMPLE_SAMPLING_FLASHINFER="1",
        SGLANG_BATCHED_TOPK_ROWS="1",
        RAY_TMPDIR=f"/tmp/slime-delta-sweep-{lr}",
        PYTHONPYCACHEPREFIX="/tmp/slime-delta-sweep-pycache",
    )
    for key in tuple(env):
        if key.startswith(("LORA_", "DELTA_PERF_")) or key in ("WANDB_RUN_ID", "WANDB_RESUME", "CUDA_VISIBLE_DEVICES"):
            env.pop(key, None)
    if "gpu_ids" in config:
        ids = gpu_ids_for(config, lr)
        if (
            len(ids) != config["gpus_per_run"]
            or len(set(ids)) != len(ids)
            or any(type(i) is not int or i < 0 for i in ids)
        ):
            raise ValueError("gpu_ids must contain gpus_per_run distinct nonnegative physical GPU indices")
        env["CUDA_VISIBLE_DEVICES"] = ",".join(map(str, ids))
        env["RAY_TMPDIR"] = f"/tmp/slime-delta-d{config['density']}-{config['gpus_per_run']}gpu-{lr}"
    env["WANDB_MODE"] = "disabled"
    cmd = [
        "bash",
        "scripts/local/run_qwen3_4b_delta_rl_sc.sh",
        "--num-rollout",
        str(config["num_rollout"]),
        "--weight-decay",
        str(config["weight_decay"]),
        "--seed",
        str(config["seed"]),
        "--rollout-seed",
        str(config["seed"]),
        "--skip-eval-before-train",
        "--tb-experiment-name",
        f"delta-rl-d{config['density']}-lr-{lr}",
    ]
    if "gpu_ids" in config or config["gpus_per_run"] != 8:
        cmd += ["--actor-num-gpus-per-node", str(config["gpus_per_run"])]
    if "selection" in config:
        cmd += ["--delta-rl-selection", config["selection"]]
        for key, option in (
            ("wanda_stats", "--delta-rl-wanda-stats"),
            ("bandit_refresh", "--delta-rl-bandit-refresh"),
            ("bandit_swap_fraction", "--delta-rl-bandit-swap-fraction"),
            ("bandit_threshold", "--delta-rl-bandit-threshold"),
        ):
            if key in config:
                cmd += [option, str(config[key])]
        env["RAY_TMPDIR"] = f"/tmp/dr-{config['selection']}-{lr}"
    if lr in config.get("diagnostics_learning_rates", []):
        cmd.append("--delta-rl-diagnostics")
    if config.get("bandit_refresh_final", False):
        cmd.append("--delta-rl-bandit-refresh-final")
    for key, option in [("save_interval", "--save-interval"), ("eval_interval", "--eval-interval")]:
        if key in config:
            cmd += [option, str(config[key])]
    if lr in config.get("save_interval_by_learning_rate", {}):
        cmd += ["--save-interval", str(config["save_interval_by_learning_rate"][lr])]
    checkpoint = directory / "checkpoints/latest_checkpointed_iteration.txt"
    if checkpoint.exists():
        step = int(checkpoint.read_text()) + 1
        if step in config["eval_steps"] and not validate_evaluations(directory, [step])[0]:
            cmd.append("--eval-on-resume")
    if "rollout_gpus_per_engine" in config:
        if config["rollout_gpus_per_engine"] not in (1, 2):
            raise ValueError("Validated rollout_gpus_per_engine values are 1 and 2")
        cmd += ["--rollout-num-gpus-per-engine", str(config["rollout_gpus_per_engine"])]
    if tracking := config.get("wandb"):
        env["WANDB_MODE"] = "online"
        env["WANDB_RUN_ID"] = config.get("wandb_run_ids", {}).get(
            lr, hashlib.sha256(str(directory.resolve()).encode()).hexdigest()[:16]
        )
        env["WANDB_RESUME"] = "allow"
        cmd += [
            "--use-wandb",
            "--wandb-mode",
            "online",
            "--wandb-project",
            tracking["project"],
            "--wandb-team",
            tracking["entity"],
            "--wandb-group",
            f"{config['name']}-lr-{lr}",
            "--disable-wandb-random-suffix",
            "--wandb-dir",
            str(directory / "tracking"),
        ]
    return cmd, env


def prepare(config):
    OUT.mkdir(parents=True, exist_ok=True)
    plan_file = OUT / "sweep_config.json"
    if plan_file.exists() and json.loads(plan_file.read_text()) != config:
        raise RuntimeError("Sweep configuration differs from existing run; use a new output directory")
    write_json(plan_file, config)
    for lr in config["learning_rates"]:
        directory = case_dir(lr)
        directory.mkdir(exist_ok=True)
        command, env = command_for(config, lr, directory)
        plan = {
            "learning_rate": lr,
            "density": config["density"],
            "method": "delta-rl",
            "weight_decay": config["weight_decay"],
            "command": [arg for arg in command if arg != "--eval-on-resume"],
            "num_rollout": config["num_rollout"],
            "eval_steps": config["eval_steps"],
        }
        if "selection" in config:
            plan["selection"] = config["selection"]
        if "train_recompute" in config:
            plan["train_recompute"] = config["train_recompute"]
        if "rollout_gpus_per_engine" in config:
            plan["rollout_gpus_per_engine"] = config["rollout_gpus_per_engine"]
        if "gpu_ids" in config:
            plan["gpu_ids"] = gpu_ids_for(config, lr)
            plan["gpus_per_run"] = config["gpus_per_run"]
        if tracking := config.get("wandb"):
            plan["wandb"] = dict(
                tracking,
                mode="online",
                run_id=env["WANDB_RUN_ID"],
                url=f"https://wandb.ai/{tracking['entity']}/{tracking['project']}/runs/{env['WANDB_RUN_ID']}",
            )
        old = directory / "run_config.json"
        if old.exists() and json.loads(old.read_text()) != plan:
            raise RuntimeError(f"Existing run configuration differs: {directory}")
        write_json(old, plan)
    summarize(config)


def summarize(config):
    if config["num_rollout"] == 50 and not config["eval_steps"]:
        (OUT / "results.md").write_text("# 50 步矩阵诊断\n\n本组仅统计矩阵梯度、换点和增量，不进行正式准确率测评。\n")
        if config.get("diagnostics_learning_rates"):
            from scripts.local.summarize_delta_diagnostics import summarize as summarize_diagnostics

            for lr in config["diagnostics_learning_rates"]:
                summarize_diagnostics(case_dir(lr))
        return
    reference_step = 100 if config["num_rollout"] == 100 else 300
    reference_math = 0.918 if reference_step == 100 else 0.932
    reference_aime = 314 / 480 if reference_step == 100 else 326 / 480
    rows = []
    for lr in config["learning_rates"]:
        for step, record in sorted(read_metrics(case_dir(lr)).items()):
            if step not in config["eval_steps"]:
                continue
            m, a = record["math500"], record["aime2024"]
            rows.append(
                [
                    lr,
                    step,
                    m["accuracy"],
                    a["accuracy"],
                    a["pass@16"],
                    100 * (m["accuracy"] - reference_math),
                    100 * (a["accuracy"] - reference_aime),
                ]
            )
    with (OUT / "results.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "lr",
                "step",
                "math500_accuracy",
                "aime_accuracy",
                "aime_pass16",
                f"math_vs_full{reference_step}_pp",
                f"aime_vs_full{reference_step}_pp",
            ]
        )
        writer.writerows(rows)
    lines = [
        f"# delta-rl {config.get('selection', 'magnitude')} density={config['density']} 学习率扫描",
        "",
        f"每组 {config['num_rollout']} step；weight decay=0.1；采样、奖励和测评参数沿用全参数配置。",
        f"执行配置：recompute={config.get('train_recompute', 'full')}；rollout 每引擎 {config.get('rollout_gpus_per_engine', 2)} 张 GPU。",
        "Base：MATH-500 91.40%，AIME 平均 accuracy 61.25%，pass@16 80.00%。",
        f"全参数 {reference_step} step：MATH-500 {reference_math:.2%}，AIME 平均 accuracy {reference_aime:.2%}，pass@16 86.67%。",
        "",
        "| LR | Step | MATH-500 | AIME 平均 accuracy | AIME pass@16 | MATH 差值（百分点） | AIME 差值（百分点） |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for lr, step, m, a, p, dm, da in rows:
        lines.append(f"| {lr} | {step} | {m:.2%} | {a:.2%} | {p:.2%} | {dm:+.2f} | {da:+.2f} |")
    if not rows:
        lines += ["", "尚无完成的正式测评结果。启动与运行状态见 `status.json`。"]
    (OUT / "results.md").write_text("\n".join(lines) + "\n")
    if config.get("diagnostics_learning_rates"):
        from scripts.local.summarize_delta_diagnostics import summarize as summarize_diagnostics

        for lr in config["diagnostics_learning_rates"]:
            summarize_diagnostics(case_dir(lr))


def gpu_status(gpu_ids=None):
    probe = subprocess.run(
        ["nvidia-smi", "--query-gpu=index,memory.used,memory.free,utilization.gpu", "--format=csv,noheader,nounits"],
        capture_output=True,
        text=True,
        timeout=20,
    )
    if probe.returncode:
        raise RuntimeError("GPU driver inaccessible: " + (probe.stdout + probe.stderr).strip())
    values = [[int(x.strip()) for x in line.split(",")] for line in probe.stdout.splitlines() if line.strip()]
    if gpu_ids is not None:
        by_id = {row[0]: row for row in values}
        missing = set(gpu_ids) - by_id.keys()
        if missing:
            raise RuntimeError(f"Requested GPUs unavailable: {sorted(missing)}")
        values = [by_id[i] for i in gpu_ids]
    return values


def clean_owned_processes(process, root, children):
    """Only stop this driver's descendants, never a shared Ray cluster or other jobs."""
    owned = list(children.values())
    try:
        if root.is_running():
            owned += root.children(recursive=True) + [root]
    except psutil.NoSuchProcess:
        pass
    for child in owned:
        try:
            child.terminate()
        except psutil.NoSuchProcess:
            pass
    # pidfd_open can reject Ray descendant thread IDs with EINVAL. Identity-aware
    # polling also works for adopted processes whose exit status we cannot reap.
    deadline = time.monotonic() + 20
    alive = owned
    while alive:
        remaining = []
        for child in alive:
            try:
                if child.is_running() and child.status() != psutil.STATUS_ZOMBIE:
                    remaining.append(child)
            except psutil.NoSuchProcess:
                pass
        alive = remaining
        if not alive or time.monotonic() >= deadline:
            break
        time.sleep(0.1)
    for child in alive:
        try:
            child.kill()
        except psutil.NoSuchProcess:
            pass
    process.wait(timeout=20)


class AdoptedDriver:
    """Monitor an existing driver without restarting it or inventing its exit code."""

    def __init__(self, snapshot):
        self.root = psutil.Process(snapshot["driver_pid"])
        if self.root.create_time() != snapshot["driver_create_time"]:
            raise RuntimeError("Driver PID was reused; refusing adoption")
        self.pid = self.root.pid
        self.returncode = None  # A non-parent cannot reap the original exit status.

    def poll(self):
        try:
            alive = self.root.is_running() and self.root.status() != psutil.STATUS_ZOMBIE
        except psutil.NoSuchProcess:
            alive = False
        return None if alive else "exited_status_unavailable"

    def wait(self, timeout):
        deadline = time.monotonic() + timeout
        while self.poll() is None:
            if time.monotonic() >= deadline:
                raise subprocess.TimeoutExpired(str(self.pid), timeout)
            time.sleep(0.1)


def run_case(config, lr, publish, adoption=None):
    directory = case_dir(lr)
    previous_status = directory / "status.json"
    if previous_status.exists() and json.loads(previous_status.read_text()).get("state") == "completed":
        valid, _ = validate_completion(directory, config)
        if valid:
            return True
    for attempt in range(config["max_attempts_per_invocation"]):
        adopted = adoption is not None and attempt == 0
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S")
        log_path = Path(adoption["log"]) if adopted else directory / f"train-{stamp}-attempt{attempt + 1}.log"
        command, env = command_for(config, lr, directory)
        error = None
        children = {}
        if adopted:
            for pid, created in adoption.get("children", []):
                try:
                    child = psutil.Process(pid)
                    if child.create_time() == created:
                        children[pid] = child
                except psutil.NoSuchProcess:
                    pass
        with log_path.open("a" if adopted else "w") as log, log_path.open() as reader:
            process = (
                AdoptedDriver(adoption)
                if adopted
                else subprocess.Popen(
                    command, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True
                )
            )
            root = psutil.Process(process.pid)
            completed = 0
            checkpoint = directory / "checkpoints/latest_checkpointed_iteration.txt"
            if checkpoint.exists():
                completed = int(checkpoint.read_text()) + 1
            last_progress = time.monotonic()
            if adopted:
                completed = adoption["completed_updates"]
                last_progress -= adoption.get("last_progress_seconds_ago", 0)
            pending = ""
            try:
                while process.poll() is None:
                    try:
                        children.update({p.pid: p for p in root.children(recursive=True)})
                    except psutil.NoSuchProcess:
                        pass
                    pending += reader.read()
                    last_newline = pending.rfind("\n")
                    if last_newline >= 0:
                        updates = parse_progress(pending[: last_newline + 1])
                        pending = pending[last_newline + 1 :]
                        if updates and max(updates) > completed:
                            completed = max(updates)
                            last_progress = time.monotonic()
                    state = {
                        "state": "running",
                        "learning_rate": lr,
                        "attempt": attempt + 1,
                        "driver_pid": process.pid,
                        "completed_updates": completed,
                        "last_progress_seconds_ago": round(time.monotonic() - last_progress),
                        "log": str(log_path),
                        "heartbeat_utc": utc(),
                    }
                    if adopted:
                        state["adopted_existing_driver"] = True
                    write_json(previous_status, state)
                    publish(**state)
                    summarize(config)
                    if time.monotonic() - last_progress > config["stalled_minutes"] * 60:
                        raise RuntimeError(f"No training-step progress for {config['stalled_minutes']} minutes")
                    time.sleep(15)
                parse_progress(pending + reader.read())
            except (RuntimeError, KeyboardInterrupt) as exc:
                error = str(exc) or "interrupted"
                if isinstance(exc, KeyboardInterrupt):
                    write_json(
                        previous_status,
                        {
                            "state": "stopped_incomplete",
                            "learning_rate": lr,
                            "completed_updates": completed,
                            "reason": "Supervisor interrupted",
                            "log": str(log_path),
                            "heartbeat_utc": utc(),
                        },
                    )
                    raise
            finally:
                clean_owned_processes(process, root, children)
        valid, reason = validate_completion(directory, config)
        complete = (adopted or process.returncode == 0) and error is None and valid
        state = {
            "state": "completed" if complete else "failed_or_incomplete",
            "learning_rate": lr,
            "exit_code": process.returncode,
            "reason": error or (f"Driver exited {process.returncode}; {reason}" if process.returncode else reason),
            "log": str(log_path),
            "heartbeat_utc": utc(),
        }
        if adopted:
            state["exit_code_unavailable_after_handoff"] = True
            state["reason"] = error or reason
        write_json(previous_status, state)
        publish(**state)
        summarize(config)
        if complete:
            return True
        if attempt + 1 < config["max_attempts_per_invocation"]:
            publish(state="retrying_from_latest_checkpoint", learning_rate=lr, previous_failure=state)
    return False


def main():
    global OUT
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--config", type=Path, default=CONFIG)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument(
        "--adopt-running", type=Path, help="Explicit driver identity snapshot for a supervision handoff"
    )
    parser.add_argument("--only-learning-rate", help="Run one case of an existing sweep, retaining all other plans")
    options = parser.parse_args()
    config = json.loads(options.config.read_text())
    rates = [options.only_learning_rate] if options.only_learning_rate else config["learning_rates"]
    if any(lr not in config["learning_rates"] for lr in rates):
        raise ValueError("Requested learning rate is absent from the sweep")
    if config.get("train_recompute", "full") not in ("full", "none"):
        raise ValueError("train_recompute must be full or none")
    OUT = options.output.resolve()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "supervisor.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        prepare(config)

        def publish(**values):
            write_json(OUT / "status.json", dict(values, supervisor_pid=os.getpid(), heartbeat_utc=utc()))

        if options.prepare_only:
            if not (OUT / "status.json").exists():
                publish(state="prepared_not_started", training_started=False)
            print(f"Prepared {len(config['learning_rates'])} independent runs in {OUT}")
            return 0
        try:
            rows = gpu_status(gpu_ids_for(config, rates[0]))
            if len(rows) < config["gpus_per_run"]:
                raise RuntimeError(f"Expected {config['gpus_per_run']} GPUs, visible: {len(rows)}")
        except (OSError, RuntimeError, subprocess.TimeoutExpired) as exc:
            publish(state="blocked_gpu_access", reason=str(exc), training_started=False)
            print(str(exc), file=sys.stderr)
            return 2

        def handle_stop(*_):
            raise KeyboardInterrupt

        signal.signal(signal.SIGTERM, handle_stop)
        try:
            if options.adopt_running:
                adoption = json.loads(options.adopt_running.read_text())
                lr = adoption["learning_rate"]
                if lr not in config["learning_rates"]:
                    raise RuntimeError("Adopted learning rate is absent from the queue")
                if not run_case(config, lr, publish, adoption=adoption):
                    publish(state="failed_or_incomplete", failed_learning_rate=lr)
                    return 1
            for lr in rates:
                if validate_completion(case_dir(lr), config)[0]:
                    continue
                while True:
                    rows = gpu_status(gpu_ids_for(config, lr))
                    # Wait for the shared GPUs; do not interrupt unrelated workloads.
                    count = config["gpus_per_run"]
                    if len(rows) >= count and all(
                        used < 2048 and utilization < 10 for _, used, _, utilization in rows[:count]
                    ):
                        break
                    publish(state="waiting_for_gpus", next_learning_rate=lr, gpu_status=rows)
                    time.sleep(30)
                if not run_case(config, lr, publish):
                    publish(
                        state="failed_or_incomplete",
                        failed_learning_rate=lr,
                        reason="Both attempts failed; inspect this case's logs before restarting",
                    )
                    return 1
            all_complete = all(validate_completion(case_dir(lr), config)[0] for lr in config["learning_rates"])
            publish(state="completed" if all_complete else "subset_completed", completed_learning_rates=rates)
            return 0
        except KeyboardInterrupt:
            publish(state="stopped_incomplete", reason="Supervisor interrupted")
            return 130
        except Exception as exc:
            publish(state="failed_or_incomplete", reason=repr(exc))
            raise


if __name__ == "__main__":
    raise SystemExit(main())

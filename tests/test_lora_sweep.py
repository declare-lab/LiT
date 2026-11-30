"""CPU checks for sweep isolation, failure detection, and completion criteria."""

import json
import subprocess
import sys

import psutil
import pytest
from scripts.local import supervise_lora_sweep as sweep


def test_four_gpu_supplement_and_100_step_reference(tmp_path, monkeypatch):
    config = dict(
        json.loads(sweep.CONFIG.read_text()),
        learning_rates=["1e-6"],
        num_rollout=100,
        eval_steps=[100],
        gpus_per_run=4,
        gpu_ids=[0, 1, 2, 3],
        train_recompute="none",
        save_interval=10,
        skip_duplicate_base_eval=True,
        wandb=dict(entity="test", project="test"),
    )
    monkeypatch.setattr(sweep, "OUT", tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    sweep.prepare(config)
    cmd, env = sweep.command_for(config, "1e-6", sweep.case_dir("1e-6"))
    assert env["CUDA_VISIBLE_DEVICES"] == "0,1,2,3"
    assert env["LORA_RANK"] == "16" and env["LORA_ALPHA"] == "32"
    assert env["WANDB_MODE"] == "online"
    assert cmd[cmd.index("--actor-num-gpus-per-node") + 1] == "4"
    assert cmd[cmd.index("--num-rollout") + 1] == "100"
    assert cmd[cmd.index("--save-interval") + 1] == "10"
    assert "--skip-eval-before-train" in cmd
    assert "math_vs_full100_pp" in (tmp_path / "results.csv").read_text()
    assert "每组 100 step" in (tmp_path / "results.md").read_text()


def test_gpu_wait_filters_only_reserved_devices(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.setattr(
        sweep.subprocess,
        "run",
        lambda *a, **k: SimpleNamespace(returncode=0, stdout="0, 0, 1000, 0\n1, 0, 1000, 0\n4, 999, 1, 100\n"),
    )
    assert sweep.gpu_status([0, 1]) == [[0, 0, 1000, 0], [1, 0, 1000, 0]]
    with pytest.raises(RuntimeError, match="unavailable"):
        sweep.gpu_status([7])


def test_supplement_final_checkpoint_eval_resume(tmp_path, monkeypatch):
    config = dict(json.loads(sweep.CONFIG.read_text()), learning_rates=["1e-6"], num_rollout=100, eval_steps=[100])
    monkeypatch.setattr(sweep, "OUT", tmp_path)
    sweep.prepare(config)
    directory = sweep.case_dir("1e-6")
    (directory / "checkpoints").mkdir()
    (directory / "checkpoints/latest_checkpointed_iteration.txt").write_text("99")
    cmd, _ = sweep.command_for(config, "1e-6", directory)
    assert "--eval-on-resume" in cmd
    sweep.prepare(config)
    assert "--eval-on-resume" not in json.loads((directory / "run_config.json").read_text())["command"]


def test_adoption_preserves_running_driver_and_log(tmp_path, monkeypatch):
    config = json.loads(sweep.CONFIG.read_text())
    monkeypatch.setattr(sweep, "OUT", tmp_path)
    directory = sweep.case_dir("6e-5")
    directory.mkdir()
    log = directory / "train.log"
    log.write_text("original log\n")
    with log.open("a") as stream:
        driver = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.3)"], stdout=stream)
    snapshot = dict(
        driver_pid=driver.pid,
        driver_create_time=psutil.Process(driver.pid).create_time(),
        log=str(log),
        completed_updates=192,
        last_progress_seconds_ago=0,
    )
    monitor = sweep.AdoptedDriver(snapshot)
    assert monitor.poll() is None and monitor.returncode is None
    with pytest.raises(RuntimeError, match="PID was reused"):
        sweep.AdoptedDriver(dict(snapshot, driver_create_time=0))
    monkeypatch.setattr(sweep, "validate_completion", lambda *_: (True, "validated artifacts"))
    monkeypatch.setattr(sweep.subprocess, "Popen", lambda *a, **k: pytest.fail("must not launch another driver"))
    states = []
    try:
        assert sweep.run_case(config, "6e-5", lambda **state: states.append(state), adoption=snapshot)
    finally:
        if driver.poll() is None:
            driver.kill()
        driver.wait()
    assert log.read_text() == "original log\n"
    assert states[0]["driver_pid"] == driver.pid and states[0]["completed_updates"] == 192
    assert states[-1]["state"] == "completed" and states[-1]["exit_code"] is None
    assert states[-1]["exit_code_unavailable_after_handoff"] is True


def test_progress_and_nonfinite():
    assert sweep.parse_progress("worker - step 99: {'train/loss': 0.1}\n") == [100]
    assert sweep.parse_progress("rollout started\n") == []
    for value in ("nan", "inf", "1e999"):
        with pytest.raises(RuntimeError):
            sweep.parse_progress(f"worker - step 100: {{'train/loss': {value}}}")


def test_cases_are_independent_and_override_full_training_defaults(tmp_path, monkeypatch):
    config = json.loads(sweep.CONFIG.read_text())
    monkeypatch.setattr(sweep, "OUT", tmp_path)
    monkeypatch.setenv("LORA_RANK_PATTERN", "unwanted.json")
    monkeypatch.setenv("TRAIN_RECOMPUTE", "none")
    sweep.prepare(config)
    run_dirs = set()
    for lr in config["learning_rates"]:
        command, env = sweep.command_for(config, lr, sweep.case_dir(lr))
        assert env["LORA_RANK"] == "16" and env["LORA_ALPHA"] == "32"
        assert env["LORA_LR"] == lr and "LORA_RANK_PATTERN" not in env
        assert env["RAY_ADDRESS"] == "local"
        assert env["TRAIN_RECOMPUTE"] == "full"
        assert command[command.index("--num-rollout") + 1] == "300"
        assert command[command.index("--weight-decay") + 1] == "0.1"
        run_dirs.add(env["SLIME_RUN_DIR"])
    assert len(run_dirs) == 8
    with pytest.raises(RuntimeError, match="configuration differs"):
        sweep.prepare(dict(config, alpha=16))


def test_completion_needs_every_eval_and_checkpoint(tmp_path):
    config = json.loads(sweep.CONFIG.read_text())
    assert sweep.validate_completion(tmp_path, config)[0] is False
    records = []
    (tmp_path / "eval").mkdir()
    for step in config["eval_steps"]:
        record = {"step": step}
        for name, problems, n in (("math500", 500, 1), ("aime2024", 30, 16)):
            record[name] = dict(
                problems=problems,
                samples_per_problem=n,
                samples=problems * n,
                accuracy=0.5,
                truncated_ratio=0,
                mean_response_tokens=100,
            )
            record[name][f"pass@{n}"] = 0.8
            (tmp_path / "eval" / f"step-{step:04d}-{name}.jsonl").write_text("{}\n" * problems * n)
        records.append(record)
    metrics = tmp_path / "eval_metrics.jsonl"
    metrics.write_text("".join(json.dumps(record) + "\n" for record in records))
    assert "checkpoint" in sweep.validate_completion(tmp_path, config)[1]
    checkpoint = tmp_path / "checkpoints/iter_0000299"
    (checkpoint / "adapter").mkdir(parents=True)
    for name in (
        ".metadata",
        "common.pt",
        "__0_0.distcp",
        "slime_lora.json",
        "adapter/adapter_model.safetensors",
        "adapter/adapter_config.json",
    ):
        (checkpoint / name).write_bytes(b"fixture")
    (checkpoint.parent / "latest_checkpointed_iteration.txt").write_text("299")
    assert sweep.validate_completion(tmp_path, config)[0] is True
    (tmp_path / "eval/step-0200-aime2024.jsonl").write_text("{}\n")
    assert "incomplete generations" in sweep.validate_completion(tmp_path, config)[1]
    records[0]["math500"]["accuracy"] = float("nan")
    metrics.write_text("".join(json.dumps(record) + "\n" for record in records))
    assert "nonfinite metrics" in sweep.validate_completion(tmp_path, config)[1]


def test_explicit_recompute_configuration_is_recorded_and_isolated(tmp_path, monkeypatch):
    config = dict(json.loads(sweep.CONFIG.read_text()), train_recompute="none")
    monkeypatch.setattr(sweep, "OUT", tmp_path)
    monkeypatch.setenv("TRAIN_RECOMPUTE", "full")
    sweep.prepare(config)
    for lr in config["learning_rates"]:
        _, env = sweep.command_for(config, lr, sweep.case_dir(lr))
        assert env["TRAIN_RECOMPUTE"] == "none"
        plan = json.loads((sweep.case_dir(lr) / "run_config.json").read_text())
        assert plan["train_recompute"] == "none"
    with pytest.raises(RuntimeError, match="configuration differs"):
        sweep.prepare(dict(config, train_recompute="full"))


def test_rollout_topology_is_explicit_and_immutable(tmp_path, monkeypatch):
    config = dict(json.loads(sweep.CONFIG.read_text()), train_recompute="none", rollout_gpus_per_engine=1)
    monkeypatch.setattr(sweep, "OUT", tmp_path)
    sweep.prepare(config)
    for lr in config["learning_rates"]:
        command, _ = sweep.command_for(config, lr, sweep.case_dir(lr))
        assert command[command.index("--rollout-num-gpus-per-engine") + 1] == "1"
        plan = json.loads((sweep.case_dir(lr) / "run_config.json").read_text())
        assert plan["rollout_gpus_per_engine"] == 1
    with pytest.raises(RuntimeError, match="configuration differs"):
        sweep.prepare(dict(config, rollout_gpus_per_engine=2))
    with pytest.raises(ValueError, match="rollout_gpus_per_engine"):
        sweep.command_for(dict(config, rollout_gpus_per_engine=3), "5e-5", tmp_path)


def test_online_tracking_has_distinct_stable_ids_and_keeps_diagnostics_out(tmp_path, monkeypatch):
    config = dict(json.loads(sweep.CONFIG.read_text()), wandb={"entity": "test-team", "project": "test-project"})
    monkeypatch.setattr(sweep, "OUT", tmp_path)
    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.setenv("WANDB_RUN_ID", "unrelated-run")
    monkeypatch.setenv("LORA_PERF_MODE", "legacy")
    sweep.prepare(config)
    ids = set()
    for lr in config["learning_rates"]:
        path = sweep.case_dir(lr)
        cmd, env = sweep.command_for(config, lr, path)
        assert "--use-wandb" in cmd and cmd[cmd.index("--wandb-mode") + 1] == "online"
        assert env["WANDB_MODE"] == "online" and env["WANDB_RESUME"] == "allow"
        assert "LORA_PERF_MODE" not in env
        assert env["WANDB_RUN_ID"] == sweep.command_for(config, lr, path)[1]["WANDB_RUN_ID"]
        assert json.loads((path / "run_config.json").read_text())["wandb"]["run_id"] == env["WANDB_RUN_ID"]
        ids.add(env["WANDB_RUN_ID"])
    assert len(ids) == 8 and "unrelated-run" not in ids
    _, env = sweep.command_for(json.loads(sweep.CONFIG.read_text()), "5e-5", tmp_path)
    assert env["WANDB_MODE"] == "disabled" and "WANDB_RUN_ID" not in env

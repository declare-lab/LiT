"""Wait for the identified Qwen3 preflight, then run only Bandit 5e-5 on GPU 4-7."""

import argparse
import fcntl
import json
import os
import signal
import time
from pathlib import Path

import psutil
from scripts.local import supervise_delta_methods as methods
from scripts.local import supervise_delta_sweep as sweep

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/delta-rl-matrix-diagnostics"


def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--validation-pid", type=int, required=True)
    parser.add_argument("--validation-create-time", type=float, required=True)
    options = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    methods.OUT = OUT
    with (OUT / "supervisor.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            proof = ROOT / "runs/delta-rl-selection-validation/bandit/passed.json"
            started = time.monotonic()
            while not proof.exists():
                try:
                    process = psutil.Process(options.validation_pid)
                    alive = (
                        process.create_time() == options.validation_create_time
                        and process.status() != psutil.STATUS_ZOMBIE
                    )
                except psutil.NoSuchProcess:
                    alive = False
                if not alive:
                    raise RuntimeError(
                        "Identified Qwen3 preflight exited without passing; formal diagnostic was not started"
                    )
                if time.monotonic() - started > 7200:
                    raise RuntimeError("Qwen3 preflight did not pass within two hours")
                methods.publish(
                    state="waiting_for_native_preflight",
                    validation_pid=process.pid,
                    gpu_ids=[4, 5, 6, 7],
                    cross_matrix_redistribution=False,
                )
                time.sleep(15)
            assert json.loads(proof.read_text())["passed"]
            assert json.loads((ROOT / "runs/delta-rl-selection-validation/sharded-adam-validation.json").read_text())[
                "passed"
            ]
            while True:
                gpu = sweep.gpu_status([4, 5, 6, 7])
                if all(used < 2048 and util < 10 for _, used, _, util in gpu):
                    break
                methods.publish(state="waiting_for_gpu_4_7", gpu_status=gpu)
                time.sleep(15)
            config_path = ROOT / "scripts/local/delta_rl_bandit_d009_4gpu_sweep.json"
            config = json.loads(config_path.read_text())
            output = ROOT / "runs" / config["name"]
            assert sweep.gpu_ids_for(config, "5e-5") == [4, 5, 6, 7]
            command = [
                str(ROOT / ".venv/bin/python"),
                "-u",
                "-m",
                "scripts.local.supervise_delta_sweep",
                "--config",
                str(config_path),
                "--output",
                str(output),
                "--only-learning-rate",
                "5e-5",
            ]
            methods.run_stage("bandit-matrix-diagnostic", command, dict(os.environ), 24 * 3600)
            valid, reason = sweep.validate_completion(output / "lr-5e-5", config)
            if not valid:
                raise RuntimeError(reason)
            from scripts.local.summarize_delta_diagnostics import summarize

            summarize(output / "lr-5e-5")
            methods.publish(
                state="completed",
                learning_rate="5e-5",
                updates=100,
                gpu_ids=[4, 5, 6, 7],
                cross_matrix_redistribution=False,
                reused_by_later_bandit_sweep=True,
                report=str(output / "lr-5e-5/diagnostics/report.md"),
            )
        except KeyboardInterrupt:
            methods.publish(state="stopped", reason="Diagnostic supervisor interrupted")
            return 130
        except Exception as exc:
            methods.publish(state="failed", reason=str(exc))
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

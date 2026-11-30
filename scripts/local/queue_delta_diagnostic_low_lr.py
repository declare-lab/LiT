"""Finish the existing matrix diagnostic, then run the independent 1e-6 case."""

import fcntl
import json
import os
import signal
import time
from pathlib import Path

from scripts.local import supervise_delta_methods as methods
from scripts.local import supervise_delta_sweep as sweep
from scripts.local.summarize_delta_diagnostic_history import summarize as history

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "runs/delta-rl-matrix-diagnostics-low-lr"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    methods.OUT = OUT
    with (OUT / "supervisor.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            upstream = (
                ROOT / "runs/qwen3-4b-delta-rl-bandit-d0.009-4gpu-sc-lr-sweep/lr-5e-5/diagnostics/stop-at-50.json"
            )
            json.loads(  # the prior sweep config must exist and parse
                (ROOT / "scripts/local/delta_rl_bandit_d009_4gpu_sweep.json").read_text()
            )
            prior_case = ROOT / "runs/qwen3-4b-delta-rl-bandit-d0.009-4gpu-sc-lr-sweep/lr-5e-5"
            started = time.monotonic()
            while True:
                state = json.loads(upstream.read_text())
                history(prior_case)
                if state["state"] == "completed":
                    from scripts.local.audit_delta_diagnostics import audit

                    if audit(prior_case)["state"] != "complete":
                        raise RuntimeError("Prior diagnostic has incomplete matrix evidence")
                    break
                if state["state"] in ("failed", "stopped"):
                    raise RuntimeError(f"Upstream diagnostic needs attention: {state}")
                from datetime import datetime, timezone

                age = (datetime.now(timezone.utc) - datetime.fromisoformat(state["heartbeat_utc"])).total_seconds()
                if age > 300 or time.monotonic() - started > 26 * 3600:
                    raise RuntimeError("Upstream diagnostic heartbeat or completion timed out")
                methods.publish(
                    state="queued_after_5e-5",
                    next_learning_rate="1e-6",
                    gpu_ids=[4, 5, 6, 7],
                    cross_matrix_redistribution=False,
                    upstream_status=state,
                    training_started=False,
                )
                time.sleep(30)
            config_path = ROOT / "scripts/local/delta_rl_bandit_diagnostic_low_lr.json"
            config = json.loads(config_path.read_text())
            assert config["learning_rates"] == ["1e-6"] and config["gpu_ids"] == [4, 5, 6, 7]
            output = ROOT / "runs" / config["name"]
            command = [
                str(ROOT / ".venv/bin/python"),
                "-u",
                "-m",
                "scripts.local.supervise_delta_sweep",
                "--config",
                str(config_path),
                "--output",
                str(output),
            ]
            methods.run_stage("bandit-diagnostic-1e-6", command, dict(os.environ), 24 * 3600)
            valid, reason = sweep.validate_completion(output / "lr-1e-6", config)
            if not valid:
                raise RuntimeError(reason)
            history(output / "lr-1e-6")
            from scripts.local.audit_delta_diagnostics import audit
            from scripts.local.report_delta_matrix_value import render

            if audit(output / "lr-1e-6")["state"] != "complete":
                raise RuntimeError("Low-LR diagnostic has incomplete matrix evidence")
            render(output / "lr-1e-6")
            methods.publish(
                state="completed",
                learning_rate="1e-6",
                updates=50,
                gpu_ids=[4, 5, 6, 7],
                cross_matrix_redistribution=False,
            )
        except KeyboardInterrupt:
            methods.publish(state="stopped", reason="Low-LR diagnostic queue interrupted")
            return 130
        except Exception as exc:
            methods.publish(state="failed", reason=str(exc))
            raise
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

import json
import sys
from types import SimpleNamespace

import pytest

from scripts.local.metrics import log_eval


@pytest.mark.parametrize("rollout_id,expected_step", [(0, 0), (99, 100)])
@pytest.mark.parametrize("num_rollout", [100, 300])
def test_online_eval_uses_completed_updates_and_distinguishes_accuracy_from_pass16(
    tmp_path, monkeypatch, rollout_id, expected_step, num_rollout
):
    monkeypatch.setenv("SLIME_RUN_DIR", str(tmp_path))
    logged = []
    monkeypatch.setitem(sys.modules, "wandb", SimpleNamespace(define_metric=lambda *a, **k: None, log=logged.append))
    configs, data = [], {}
    for name, count in [("math500", 1), ("aime2024", 16)]:
        dataset = tmp_path / f"{name}.jsonl"
        dataset.write_text("{}\n")
        configs.append(SimpleNamespace(name=name, path=str(dataset), n_samples_per_eval_prompt=count))
        samples = [
            SimpleNamespace(
                index=i,
                prompt="test",
                response="test",
                label="1",
                response_length=2,
                status=SimpleNamespace(name="COMPLETED"),
            )
            for i in range(count)
        ]
        data[name] = {"samples": samples, "rewards": [1] + [0] * (count - 1), "truncated": [False] * count}
    args = SimpleNamespace(
        skip_eval_before_train=False, lora_rank=16, use_wandb=True, eval_datasets=configs, num_rollout=num_rollout
    )
    assert log_eval(rollout_id, args, data, {}) is False
    assert logged[0]["benchmark/completed_updates"] == expected_step
    assert logged[0]["benchmark/aime2024/accuracy"] == 1 / 16
    assert logged[0]["benchmark/aime2024/pass@16"] == 1
    assert logged[0]["benchmark/full_reference_step"] == num_rollout
    reference = 314 / 480 if num_rollout == 100 else 326 / 480
    assert logged[0][f"benchmark/aime2024_vs_full{num_rollout}_pp"] == pytest.approx(100 * (1 / 16 - reference))
    assert json.loads((tmp_path / "eval_metrics.jsonl").read_text())["step"] == expected_step

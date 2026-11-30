import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml


def test_eval_config_only_changes_answer_limit():
    old = yaml.safe_load(Path("scripts/local/eval_16k.yaml").read_text())
    new = yaml.safe_load(Path("scripts/local/eval_32k.yaml").read_text())
    assert new["eval"]["defaults"]["max_response_len"] == 32768
    new["eval"]["defaults"]["max_response_len"] = 16384
    assert new == old


@pytest.mark.parametrize("base,loaded_step", [(False, 100), (False, 300), (True, 0), (True, 1), (True, 100)])
@pytest.mark.parametrize("response_limit,selective", [(32768, False), (40000, False), (40000, True)])
def test_checkpoint_evaluation_never_trains_or_saves(
    tmp_path, monkeypatch, base, loaded_step, response_limit, selective
):
    import os

    monkeypatch.setenv("SLIME_RUN_DIR", str(tmp_path))
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7")
    monkeypatch.setenv("SLIME_EVAL_BASE", "1" if base else "0")
    monkeypatch.setenv("SLIME_EVAL_RESPONSE_LIMIT", str(response_limit))
    if selective:
        monkeypatch.setenv("SLIME_EVAL_TRUNCATED_SOURCE", str(tmp_path / "original32k"))
    else:
        monkeypatch.delenv("SLIME_EVAL_TRUNCATED_SOURCE", raising=False)
    source = tmp_path / "source"
    source.mkdir()
    if base:
        (source / "config.json").write_text("{}")
        (source / "model.safetensors").touch()
    else:
        (source / "latest_checkpointed_iteration.txt").write_text("99")
    args = SimpleNamespace(
        num_rollout=100,
        skip_eval_before_train=True,
        no_load_optim=True,
        no_load_rng=True,
        custom_eval_rollout_log_function_path="scripts.local.eval_truncated.log_eval",
        load=str(source),
        hf_checkpoint=str(source),
        offload_rollout=True,
        eval_datasets=[
            SimpleNamespace(
                name="math500",
                max_response_len=response_limit,
                n_samples_per_eval_prompt=1,
                temperature=1.0,
                top_p=1.0,
                top_k=-1,
            )
        ],
    )
    calls = []

    def action(name):
        return SimpleNamespace(remote=lambda *a, **k: calls.append((name, a)))

    manager = SimpleNamespace(
        onload_weights=action("weights"), onload_kv=action("kv"), eval=action("eval"), dispose=action("dispose")
    )
    # No train, optimizer or save attributes: accidental use would fail.
    actor = SimpleNamespace(update_weights=lambda: calls.append(("update_weights", ())))

    def models(*a):
        args.start_rollout_id = loaded_step
        return actor, None

    fn = next(
        n
        for n in ast.parse(Path("scripts/local/evaluate_checkpoint.py").read_text()).body
        if isinstance(n, ast.FunctionDef)
    )
    env = dict(
        Path=Path,
        os=os,
        json=json,
        ray=SimpleNamespace(get=lambda x: x),
        configure_logger=lambda: None,
        init_tracking=lambda a: None,
        finish_tracking=lambda a: None,
        create_placement_groups=lambda a: {"rollout": None},
        create_rollout_manager=lambda *a: (manager, 1),
        create_training_models=models,
    )
    exec(compile(ast.Module(body=[fn], type_ignores=[]), "<test>", "exec"), env)
    if loaded_step != (0 if base else 100):
        with pytest.raises(AssertionError):
            env["evaluate"](args)
        assert not calls
    else:
        env["evaluate"](args)
        assert ("eval", (0 if base else 99,)) in calls
        manifest = json.loads((tmp_path / "loaded_checkpoint.json").read_text())
        assert manifest["additional_training_updates"] == 0 and manifest["max_response_len"] == response_limit
        assert manifest["completed_training_updates"] == (0 if base else 100)
        assert manifest["model_kind"] == ("base" if base else "trained")
        assert manifest["evaluation_kind"] == ("truncated_resample" if selective else "full")
        if base:
            assert not args.skip_eval_before_train
            assert manifest["checkpoint"] == str(source)


def test_comparison_includes_base_step_zero(tmp_path, monkeypatch):
    from scripts.local import supervise_eval_32k as queue

    monkeypatch.setattr(queue, "OUT", tmp_path)
    monkeypatch.setattr(queue, "complete", lambda _: False)
    metric = dict(accuracy=0.5, **{"pass@16": 0.75}, truncated_ratio=0.1, mean_response_tokens=1234)
    base_record = dict(math500=metric, aime2024=metric)
    monkeypatch.setattr(queue, "read_metrics", lambda _: {0: base_record})
    queue.summarize()
    table = (tmp_path / "comparison.md").read_text()
    assert "| Base（未训练） | — | 16384 | 50.00% | 50.00% | 75.00%" in table
    assert "| 全参数 |" not in table  # Never substitute step 0 for a trained checkpoint.

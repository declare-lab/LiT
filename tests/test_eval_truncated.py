from types import SimpleNamespace

import pytest

from scripts.local import eval_truncated as module


def row(index, reward=0, status="TRUNCATED", step=100, n=16):
    return dict(
        index=index,
        problem_index=index // n,
        step=step,
        prompt=f"formatted prompt {index//n}",
        label="42",
        response="old",
        response_length=32768 if status == "TRUNCATED" else 100,
        reward=reward,
        status=status,
    )


def test_replaces_failed_and_successful_truncated_slots_without_best_of():
    original = [row(0, 1), row(1, 0), row(2, 1, "COMPLETED"), row(3, 0, "COMPLETED")]
    retry0 = dict(original[0], response="new wrong", reward=0, status="COMPLETED", response_length=200)
    retry1 = dict(original[1], response="new correct", reward=1, status="COMPLETED", response_length=300)
    merged = module.merge_rows(original, [retry1, retry0])  # Completion order must not affect slot IDs.
    assert merged[0]["reward"] == 0 and merged[1]["reward"] == 1
    assert merged[2:] == original[2:]
    assert original[0]["reward"] == 1


@pytest.mark.parametrize("indices", [[0], [0, 0], [0, 1, 2]])
def test_rejects_missing_duplicate_or_nontruncated_replacement(indices):
    original = [row(0), row(1), row(2, 1, "COMPLETED")]
    with pytest.raises(AssertionError):
        module.merge_rows(original, [dict(original[i]) for i in indices])


def test_recomputes_pass16_using_original_groups():
    original = [row(i, 0, "COMPLETED") for i in range(32)]
    original[0]["status"] = "TRUNCATED"
    original[1]["status"] = "TRUNCATED"
    # Two successes in one original problem are ONE pass, not two.
    retries = [dict(original[i], reward=1, status="COMPLETED", response_length=200) for i in (0, 1)]
    metrics = module.summarize_rows(module.merge_rows(original, retries), 2, 16)
    assert metrics["accuracy"] == 2 / 32 and metrics["pass@16"] == 0.5 and metrics["samples"] == 32


def fixture_source(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    module.write_json(
        source / "loaded_checkpoint.json",
        dict(
            max_response_len=32768,
            additional_training_updates=0,
            completed_training_updates=100,
            checkpoint="/original/iter_0000099",
        ),
    )
    for name, (problems, n) in module.TASKS.items():
        rows = [row(i, 1, "COMPLETED", n=n) for i in range(problems * n)]
        if name == "aime2024":
            rows[3] = row(3)
        module.write_rows(source / "eval" / f"step-0100-{name}.jsonl", rows)
    return source


def test_extract_exact_prompts_merge_and_validate_artifacts(tmp_path):
    source = fixture_source(tmp_path)
    out = tmp_path / "out"
    plan = module.prepare(source, out, SimpleNamespace(encode=lambda *a, **kw: [1] * 100))
    assert plan["total_retries"] == 1 and plan["datasets"]["aime2024"]["selected_indices"] == [3]
    import yaml

    config = yaml.safe_load((out / "eval_40k_selected.yaml").read_text())
    assert config["eval"]["defaults"]["apply_chat_template"] is False
    assert config["eval"]["datasets"][0]["n_samples_per_eval_prompt"] == 1
    assert len(config["eval"]["datasets"]) == 1
    new = dict(row(3), response="42", response_length=40000, reward=1, status="COMPLETED")
    summary = module.finish(out, {"aime2024": [new]})
    assert summary["aime2024"]["samples"] == 480 and summary["aime2024"]["accuracy"] == 1
    assert module.complete(out)
    original = module.read_rows(source / "eval/step-0100-aime2024.jsonl")
    merged = module.read_rows(out / "eval/step-0100-aime2024.jsonl")
    assert all(a == b for a, b in zip(original, merged, strict=False) if a["index"] != 3)
    assert original[3]["reward"] == 0
    (out / "eval_metrics.jsonl").write_text("{}\n")
    assert not module.complete(out)


def test_rejects_context_overflow(tmp_path):
    source = fixture_source(tmp_path)
    with pytest.raises(AssertionError):
        module.prepare(source, tmp_path / "out", SimpleNamespace(encode=lambda *a, **kw: [1] * 961))


def test_rejects_changed_source_before_merge(tmp_path):
    source = fixture_source(tmp_path)
    out = tmp_path / "out"
    module.prepare(source, out, SimpleNamespace(encode=lambda *a, **kw: [1] * 100))
    path = source / "eval/step-0100-aime2024.jsonl"
    path.write_text(path.read_text() + "\n")
    with pytest.raises(AssertionError, match="source changed"):
        module.finish(out, {"aime2024": [dict(row(3), response="new")]})

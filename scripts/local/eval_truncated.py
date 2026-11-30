"""One new draw per truncated 32k slot; preserve all other draws and their grouping."""

import hashlib
import json
import os
from collections import defaultdict
from pathlib import Path

TASKS = {"math500": (500, 1), "aime2024": (30, 16)}


def read_rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")
    tmp.replace(path)


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)


def summarize_rows(rows, problems, samples_per_problem):
    assert len(rows) == problems * samples_per_problem
    assert {r["index"] for r in rows} == set(range(len(rows)))
    groups = defaultdict(list)
    for row in rows:
        assert row["problem_index"] == row["index"] // samples_per_problem
        assert row["reward"] in (0, 1) and row["status"] in ("COMPLETED", "TRUNCATED")
        groups[row["problem_index"]].append(row["reward"])
    assert len(groups) == problems and all(len(v) == samples_per_problem for v in groups.values())
    return dict(
        problems=problems,
        samples_per_problem=samples_per_problem,
        samples=len(rows),
        accuracy=sum(r["reward"] for r in rows) / len(rows),
        **{f"pass@{samples_per_problem}": sum(any(v) for v in groups.values()) / problems},
        truncated_ratio=sum(r["status"] == "TRUNCATED" for r in rows) / len(rows),
        mean_response_tokens=sum(r["response_length"] for r in rows) / len(rows),
    )


def merge_rows(original, replacements):
    """Replace exactly the truncated slots, never choose the better of old/new rewards."""
    selected = {r["index"] for r in original if r["status"] == "TRUNCATED"}
    assert len({r["index"] for r in replacements}) == len(replacements), "duplicate replacement"
    assert {r["index"] for r in replacements} == selected, "missing or unexpected replacement"
    by_index = {r["index"]: r for r in replacements}
    merged = []
    for old in original:
        if old["index"] not in selected:
            merged.append(old)
            continue
        new = by_index[old["index"]]
        for key in ("step", "index", "problem_index", "prompt", "label"):
            assert new[key] == old[key], (key, old["index"])
        assert new["status"] in ("COMPLETED", "TRUNCATED")
        assert 0 < new["response_length"] <= 40000 and new["reward"] in (0, 1)
        merged.append(new)
    return merged


def prepare(source, out, tokenizer):
    """Snapshot immutable source identity and write one input row per truncated draw."""
    import yaml

    source, out = Path(source), Path(out)
    loaded = json.loads((source / "loaded_checkpoint.json").read_text())
    assert loaded["max_response_len"] == 32768 and loaded["additional_training_updates"] == 0
    step = loaded["completed_training_updates"]
    plan = dict(
        source=str(source.resolve()),
        source_manifest_sha256=digest(source / "loaded_checkpoint.json"),
        step=step,
        policy="replace_each_truncated_slot_once_from_original_prompt",
        response_limit=40000,
        total_context_limit=40960,
        datasets={},
        total_retries=0,
    )
    config = yaml.safe_load(Path("scripts/local/eval_32k.yaml").read_text())
    config["eval"]["defaults"].update(max_response_len=40000, apply_chat_template=False, metadata_key="metadata")
    config["eval"]["datasets"] = []
    for name in TASKS:
        path = source / "eval" / f"step-{step:04d}-{name}.jsonl"
        rows = read_rows(path)
        summarize_rows(rows, *TASKS[name])
        selected = sorted((r for r in rows if r["status"] == "TRUNCATED"), key=lambda r: r["index"])
        inputs = []
        for row in selected:
            assert isinstance(row["prompt"], str)
            prompt_length = len(tokenizer.encode(row["prompt"], add_special_tokens=False))
            assert prompt_length + 40000 <= 40960, (name, row["index"], prompt_length)
            inputs.append(
                dict(
                    prompt=row["prompt"],
                    label=row["label"],
                    metadata=dict(original_index=row["index"], prompt_tokens=prompt_length),
                )
            )
        input_path = out / "inputs" / f"{name}.jsonl"
        write_rows(input_path, inputs)
        plan["datasets"][name] = dict(
            source_sha256=digest(path),
            selected_indices=[r["index"] for r in selected],
            input_sha256=digest(input_path),
            input_path=str(input_path.resolve()),
        )
        plan["total_retries"] += len(selected)
        if selected:
            config["eval"]["datasets"].append(
                dict(name=name, path=str(input_path.resolve()), n_samples_per_eval_prompt=1)
            )
    write_json(out / "selection.json", plan)
    (out / "eval_40k_selected.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    return plan


def finish(out, replacements_by_task):
    out = Path(out)
    plan = json.loads((out / "selection.json").read_text())
    source, step = Path(plan["source"]), plan["step"]
    assert digest(source / "loaded_checkpoint.json") == plan["source_manifest_sha256"]
    summary = dict(
        step=step,
        evaluation_kind="32k_plus_truncated_40k_resample",
        source=str(source),
        additional_training_updates=0,
        retry_limit=40000,
        total_retries=plan["total_retries"],
        replacement_diagnostics={},
    )
    for name, dimensions in TASKS.items():
        path = source / "eval" / f"step-{step:04d}-{name}.jsonl"
        assert digest(path) == plan["datasets"][name]["source_sha256"], "source changed"
        original = read_rows(path)
        replacements = replacements_by_task.get(name, [])
        merged = merge_rows(original, replacements)
        summary[name] = summarize_rows(merged, *dimensions)
        old_selected = [r for r in original if r["status"] == "TRUNCATED"]
        summary["replacement_diagnostics"][name] = dict(
            retried=len(replacements),
            old_correct=sum(r["reward"] for r in old_selected),
            new_correct=sum(r["reward"] for r in replacements),
            still_truncated=sum(r["status"] == "TRUNCATED" for r in replacements),
            original_generated_tokens=sum(r["response_length"] for r in original),
            extra_generated_tokens=sum(r["response_length"] for r in replacements),
        )
        write_rows(out / "retries" / f"{name}.jsonl", replacements)
        write_rows(out / "eval" / f"step-{step:04d}-{name}.jsonl", merged)
    write_rows(out / "eval_metrics.jsonl", [summary])
    artifacts = [out / "eval_metrics.jsonl", out / "selection.json"]
    artifacts += list((out / "eval").glob("*.jsonl")) + list((out / "retries").glob("*.jsonl"))
    write_json(
        out / "complete.json",
        dict(
            state="completed",
            total_retries=plan["total_retries"],
            artifacts={str(p.relative_to(out)): digest(p) for p in artifacts},
        ),
    )
    return summary


def complete(out):
    out = Path(out)
    if not (out / "complete.json").exists():
        return False
    record = json.loads((out / "complete.json").read_text())
    return all((out / p).exists() and digest(out / p) == sha for p, sha in record["artifacts"].items())


def log_eval(rollout_id, args, data, extra_metrics):
    out = Path(os.environ["SLIME_RUN_DIR"])
    plan = json.loads((out / "selection.json").read_text())
    assert Path(os.environ["SLIME_EVAL_TRUNCATED_SOURCE"]).resolve() == Path(plan["source"]).resolve()
    loaded = json.loads((out / "loaded_checkpoint.json").read_text())
    original_loaded = json.loads((Path(plan["source"]) / "loaded_checkpoint.json").read_text())
    assert loaded["checkpoint"] == original_loaded["checkpoint"]
    assert loaded["completed_training_updates"] == plan["step"] and loaded["additional_training_updates"] == 0
    assert loaded["max_response_len"] == 40000 and loaded["physical_gpu_ids"] == "4,5,6,7"
    assert rollout_id == (0 if plan["step"] == 0 else plan["step"] - 1)
    expected_tasks = {name for name, spec in plan["datasets"].items() if spec["selected_indices"]}
    assert set(data) == expected_tasks
    replacements = {}
    for name, result in data.items():
        spec = plan["datasets"][name]
        input_path = Path(spec["input_path"])
        assert digest(input_path) == spec["input_sha256"]
        original = {
            r["index"]: r for r in read_rows(Path(plan["source"]) / "eval" / f"step-{plan['step']:04d}-{name}.jsonl")
        }
        assert len(result["samples"]) == len(spec["selected_indices"]) == len(result["rewards"])
        assert {s.index for s in result["samples"]} == set(range(len(spec["selected_indices"])))
        replacements[name] = []
        for sample, reward in zip(result["samples"], result["rewards"], strict=True):
            index = spec["selected_indices"][sample.index]
            assert sample.metadata["original_index"] == index
            old = original[index]
            assert sample.prompt == old["prompt"] and sample.label == old["label"]
            replacements[name].append(
                dict(
                    step=plan["step"],
                    index=index,
                    problem_index=old["problem_index"],
                    prompt=sample.prompt,
                    label=sample.label,
                    response=sample.response,
                    reward=float(reward),
                    response_length=sample.response_length,
                    status=sample.status.name,
                    rerun_max_response_tokens=40000,
                    original_reward=old["reward"],
                    original_response_length=old["response_length"],
                )
            )
    summary = finish(out, replacements)
    print("SAVED_SELECTIVE_EVAL " + json.dumps(summary), flush=True)
    return True  # Standard n=1 subset aggregation is not the merged AIME pass@16.

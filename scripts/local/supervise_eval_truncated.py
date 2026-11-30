"""Resume-safe 40,000-token retries for only truncated draws in the 32k evaluation."""

import csv
import fcntl
import json
import os
import signal
import subprocess
import time

import psutil
from scripts.local import eval_truncated as records
from scripts.local.supervise_delta_sweep import clean_owned_processes, gpu_status, read_metrics, utc, write_json
from scripts.local.supervise_eval_32k import CASES
from scripts.local.supervise_eval_32k import OUT as SOURCE
from scripts.local.supervise_eval_32k import ROOT
from scripts.local.supervise_eval_32k import complete as source_complete

OUT = ROOT / "runs/qwen3-4b-step100-truncated40k"


def summarize():
    rows = []
    for key, method, lr, *_ in CASES:
        step = 0 if key == "base" else 100
        original = read_metrics(SOURCE / key).get(step)
        if not original:
            continue
        for setting, path in [("32k", SOURCE / key), ("32k + truncated 40k rerun", OUT / key)]:
            if path.parent == OUT and not records.complete(path):
                continue
            result = read_metrics(path)[step]
            m, a = result["math500"], result["aime2024"]
            rows.append(
                [
                    key,
                    method,
                    lr,
                    setting,
                    result.get("total_retries", 0),
                    m["accuracy"],
                    a["accuracy"],
                    a["pass@16"],
                    m["truncated_ratio"],
                    a["truncated_ratio"],
                    m["mean_response_tokens"],
                    a["mean_response_tokens"],
                ]
            )
    with (OUT / "comparison.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "case",
                "method",
                "lr",
                "setting",
                "retried_slots",
                "math500_accuracy",
                "aime_accuracy",
                "aime_pass16",
                "math500_truncation",
                "aime_truncation",
                "math500_mean_tokens",
                "aime_mean_tokens",
            ]
        )
        writer.writerows(rows)
    lines = [
        "# Base 与 100-step 模型：32k 截断样本单次 40k 重跑",
        "",
        "40k 指回答上限 40,000 tokens。只对原 32k 标记为 TRUNCATED 的样本从原始 prompt 重新抽样一次；",
        "直接替换对应 index，不取两次较优结果，不增加每题样本数。其他回答逐条保留。",
        "这是选择性重采样的合并成绩，不等同于所有样本统一 40k 的首次采样；原始 32k 结果独立保留。",
        "每组 eval_metrics.jsonl 的 replacement_diagnostics 另外记录原始及新增生成 token 开销。",
        "",
        "| 方法 | LR | 设置 | 重跑条数 | MATH | AIME accuracy | AIME pass@16 | MATH 截断 | AIME 截断 |",
        "|---|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for _, method, lr, setting, count, m, a, p, mt, at, *_ in rows:
        lines.append(f"| {method} | {lr} | {setting} | {count} | {m:.2%} | {a:.2%} | {p:.2%} | {mt:.2%} | {at:.2%} |")
    (OUT / "comparison.md").write_text("\n".join(lines) + "\n")


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "supervisor.lock").open("a") as own_lock:
        fcntl.flock(own_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)

        def publish(**data):
            write_json(OUT / "status.json", dict(data, supervisor_pid=os.getpid(), heartbeat_utc=utc()))

        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
        # Share the original queue lock, so Base 32k finishes before we touch GPUs 4-7.
        with (SOURCE / "supervisor.lock").open("a") as gpu_lock:
            while True:
                try:
                    fcntl.flock(gpu_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    publish(state="waiting_for_32k_queue", total_cases=len(CASES))
                    time.sleep(5)
            path = None
            try:
                missing = [key for key, *_ in CASES if not source_complete(SOURCE / key)]
                if missing:
                    raise RuntimeError(f"32k source evaluations incomplete: {missing}")
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(ROOT / "model/Qwen3-4B")
                plans = []
                for key, *_ in CASES:
                    path = OUT / key
                    if records.complete(path):
                        plan = json.loads((path / "selection.json").read_text())
                    else:
                        plan = records.prepare(SOURCE / key, path, tokenizer)
                    plans.append(dict(case=key, selected_count=plan["total_retries"], step=plan["step"]))
                write_json(
                    OUT / "plan.json",
                    dict(
                        cases=plans,
                        gpu_ids=[4, 5, 6, 7],
                        response_limit=40000,
                        policy="one fresh draw for each truncated 32k slot; unconditional replacement",
                    ),
                )
                completed_count = sum(records.complete(OUT / p["case"]) for p in plans)
                for plan in plans:
                    key = plan["case"]
                    path = OUT / key
                    if records.complete(path):
                        continue
                    if plan["selected_count"] == 0:
                        records.finish(path, {})
                        completed_count += 1
                        write_json(
                            path / "status.json", dict(state="completed_no_retries_needed", heartbeat_utc=utc())
                        )
                        summarize()
                        continue
                    while any(mem >= 2048 or util >= 10 for _, mem, _, util in gpu_status([4, 5, 6, 7])):
                        publish(state="waiting_for_gpus", case=key)
                        time.sleep(15)
                    source_plan = json.loads((SOURCE / key / "run_config.json").read_text())
                    cmd = source_plan["command"] + [
                        "--eval-config",
                        str(path / "eval_40k_selected.yaml"),
                        "--custom-eval-rollout-log-function-path",
                        "scripts.local.eval_truncated.log_eval",
                        "--sglang-context-length",
                        "40960",
                    ]
                    env = dict(
                        os.environ,
                        CUDA_VISIBLE_DEVICES="4,5,6,7",
                        SLIME_RUN_DIR=str(path),
                        RAY_ADDRESS="local",
                        RAY_TMPDIR=f"/tmp/e40-{key}",
                        WANDB_MODE="disabled",
                        PYTHONPYCACHEPREFIX="/tmp/slime-eval40-pycache",
                        SGLANG_SIMPLE_SAMPLING_FLASHINFER="1",
                        SGLANG_BATCHED_TOPK_ROWS="1",
                        SLIME_EVAL_RESPONSE_LIMIT="40000",
                        SLIME_EVAL_TRUNCATED_SOURCE=str(SOURCE / key),
                    )
                    for k in ["WANDB_SERVICE", "WANDB_RUN_ID", "WANDB_RESUME", "LORA_RANK_PATTERN", "SLIME_EVAL_BASE"]:
                        env.pop(k, None)
                    if key == "base":
                        env["SLIME_EVAL_BASE"] = "1"
                    write_json(
                        path / "run_config.json",
                        dict(
                            source_plan,
                            command=cmd,
                            max_response_len=40000,
                            evaluation_kind="truncated_resample",
                            selected_count=plan["selected_count"],
                        ),
                    )
                    log = path / ("eval-" + utc().replace(":", "") + ".log")
                    children = {}
                    started = time.monotonic()
                    with log.open("w") as stream:
                        proc = subprocess.Popen(
                            cmd,
                            cwd=ROOT,
                            env=env,
                            stdin=subprocess.DEVNULL,
                            stdout=stream,
                            stderr=subprocess.STDOUT,
                            start_new_session=True,
                        )
                        root = psutil.Process(proc.pid)
                        try:
                            while proc.poll() is None:
                                try:
                                    children.update({p.pid: p for p in root.children(recursive=True)})
                                except psutil.NoSuchProcess:
                                    pass
                                state = dict(
                                    state="evaluating",
                                    case=key,
                                    driver_pid=proc.pid,
                                    log=str(log),
                                    retried_slots=plan["selected_count"],
                                    elapsed_seconds=round(time.monotonic() - started),
                                    completed_cases=completed_count,
                                    total_cases=len(plans),
                                )
                                write_json(path / "status.json", dict(state, heartbeat_utc=utc()))
                                publish(**state)
                                if time.monotonic() - started > 2 * 3600:
                                    raise RuntimeError(f"{key}: retries exceeded 2 hours")
                                time.sleep(5)
                        finally:
                            clean_owned_processes(proc, root, children)
                    if proc.returncode or not records.complete(path):
                        raise RuntimeError(f"{key} failed or incomplete; exit={proc.returncode}; log={log}")
                    write_json(path / "status.json", dict(state="completed", heartbeat_utc=utc(), log=str(log)))
                    completed_count += 1
                    summarize()
                summarize()
                publish(state="completed", completed_cases=len(plans), total_cases=len(plans))
            except KeyboardInterrupt:
                publish(state="stopped")
                return 130
            except Exception as exc:
                if path is not None:
                    write_json(path / "status.json", dict(state="failed", reason=str(exc), heartbeat_utc=utc()))
                publish(state="failed", reason=str(exc))
                raise


if __name__ == "__main__":
    main()

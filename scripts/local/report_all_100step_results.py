"""Collect verified Base/100-update evaluations without mixing sampling protocols."""

import csv
import json
from datetime import datetime, timezone

from scripts.local.eval_truncated import complete as retry_complete
from scripts.local.supervise_delta_sweep import read_metrics, validate_evaluations
from scripts.local.supervise_eval_32k import CASES
from scripts.local.supervise_eval_32k import OUT as EVAL32
from scripts.local.supervise_eval_32k import ROOT
from scripts.local.supervise_eval_32k import complete as complete32

RETRIES = ROOT / "runs/qwen3-4b-step100-truncated40k"
REPORT = ROOT / "runs/all-100step-results"


def collect():
    cases = [
        (key, method, lr, ROOT / "runs" / source, 0 if key == "base" else 100) for key, method, lr, source, *_ in CASES
    ]
    cases.append(
        (
            "lora-r16-lr1e-6",
            "LoRA r16/a32",
            "1e-6",
            ROOT / "runs/qwen3-4b-lora-r16-a32-sc-lr1e-6-100steps/lr-1e-6",
            100,
        )
    )
    for method, dirname, lrs in [
        ("Wanda d=0.009", "qwen3-4b-delta-rl-wanda-d0.009-4gpu-sc-lr-sweep", ["1e-6", "5e-5", "6e-5"]),
        ("LoRA r5/a10", "qwen3-4b-lora-r5-a10-sc-100steps", ["5e-5", "6e-5"]),
        ("Bandit d=0.009", "qwen3-4b-delta-rl-bandit-d0.009-4gpu-formal-sc-lr-sweep", ["1e-6", "5e-5", "6e-5"]),
    ]:
        for lr in lrs:
            cases.append((dirname + "-" + lr, method, lr, ROOT / "runs" / dirname / f"lr-{lr}", 100))
    rows = []
    pending = []
    initial_keys = {c[0] for c in CASES}
    for key, method, lr, source, step in cases:
        for protocol, path, valid in [
            ("16k", source, validate_evaluations(source, [step])[0]),
            ("32k", EVAL32 / key, key in initial_keys and complete32(EVAL32 / key)),
            ("32k+truncated40k", RETRIES / key, key in initial_keys and retry_complete(RETRIES / key)),
        ]:
            if not valid:
                if protocol == "16k":
                    pending.append(dict(method=method, lr=lr, source=str(source)))
                continue
            result = read_metrics(path)[step]
            m, a = result["math500"], result["aime2024"]
            d = result.get("replacement_diagnostics", {})
            rows.append(
                dict(
                    case=key,
                    method=method,
                    lr=lr,
                    step=step,
                    protocol=protocol,
                    math500_accuracy=m["accuracy"],
                    aime_accuracy=a["accuracy"],
                    aime_pass16=a["pass@16"],
                    math500_truncation=m["truncated_ratio"],
                    aime_truncation=a["truncated_ratio"],
                    math500_mean_tokens=m["mean_response_tokens"],
                    aime_mean_tokens=a["mean_response_tokens"],
                    retried_slots=result.get("total_retries", 0),
                    retry_correct=sum(v["new_correct"] for v in d.values()) if d else 0,
                    extra_generated_tokens=sum(v["extra_generated_tokens"] for v in d.values()) if d else 0,
                    source=str(path / "eval_metrics.jsonl"),
                )
            )
    return rows, pending


def main():
    REPORT.mkdir(parents=True, exist_ok=True)
    rows, pending = collect()
    with (REPORT / "results.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = [
        "# Base 与全部已完成 100-step 结果",
        "",
        "更新 UTC：" + datetime.now(timezone.utc).isoformat(),
        "",
        "Base 是本次 RL 训练前的 Qwen/Qwen3-4B。其他行均为 100 次训练更新后的模型。",
        "MATH-500：500×1；AIME 2024：30×16；temperature=1、top-p=1、top-k=-1、BF16、deepscaler。",
        "40k 合并列只对原 32k 截断位置重新采样一次并替换，不取两次最好答案；不是统一 40k 首次采样。",
        "重复抽样及额外推理开销会影响解释。所有未截断位置保持原记录；原始成绩独立保留。",
        "",
    ]
    for protocol, title in [
        ("16k", "原始 16k"),
        ("32k", "完整 32k 重测"),
        ("32k+truncated40k", "32k + 截断样本单次 40k 重跑合并"),
    ]:
        lines += [
            "## " + title,
            "",
            "| 方法 | LR | MATH | AIME accuracy | AIME pass@16 | MATH 截断 | AIME 截断 |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        for r in rows:
            if r["protocol"] != protocol:
                continue
            lines.append(
                f"| {r['method']} | {r['lr']} | {r['math500_accuracy']:.2%} | {r['aime_accuracy']:.2%} | {r['aime_pass16']:.2%} | {r['math500_truncation']:.2%} | {r['aime_truncation']:.2%} |"
            )
        lines += [""]
    lines += [
        "## 40k 补测的额外计算与长度",
        "",
        "| 方法 | LR | 重跑条数 | 重跑中正确条数 | 额外生成 tokens | 合并 MATH 平均长度 | 合并 AIME 平均长度 |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for r in rows:
        if r["protocol"] != "32k+truncated40k":
            continue
        lines.append(
            f"| {r['method']} | {r['lr']} | {r['retried_slots']} | {r['retry_correct']:.0f} | {r['extra_generated_tokens']} | {r['math500_mean_tokens']:.1f} | {r['aime_mean_tokens']:.1f} |"
        )
    lines += ["", "## 尚无完整 100-step 测评的训练组", ""]
    lines += [f"- {p['method']}，LR={p['lr']}" for p in pending] or ["无。"]
    lines += ["", "逐组来源与完整精度数值见 results.csv；未满足样本数核验的结果不列入表。", ""]
    (REPORT / "results.md").write_text("\n".join(lines))
    (REPORT / "results.json").write_text(
        json.dumps(dict(rows=rows, pending=pending), ensure_ascii=False, indent=2) + "\n"
    )
    print(
        json.dumps(dict(report=str(REPORT / "results.md"), result_rows=len(rows), pending_training_cases=len(pending)))
    )


if __name__ == "__main__":
    main()

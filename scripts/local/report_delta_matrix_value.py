"""Read-only report joining gradient, refresh and delta evidence per matrix."""

import argparse
import json
import statistics
import time
from pathlib import Path

from scripts.local.summarize_delta_diagnostics import read_rows, supplementary_columns


def render(directory):
    directory = Path(directory)
    output = directory / "diagnostics"
    commits = {(r["step"], r["phase"]): r["projections"] for r in read_rows(output / "snapshots.jsonl")}
    groups = {}
    for row in read_rows(output / "projections.jsonl"):
        key = row["step"], row["phase"]
        if key in commits and row["selected_mean_abs_gradient"] is not None:
            groups.setdefault(key, {})[row["projection"]] = row
    complete = {key: rows for key, rows in groups.items() if len(rows) == commits[key]}
    if not complete:
        return
    (step, phase), by_name = max(complete.items())
    rows = list(by_name.values())
    windows = {(r["gradient_window_first_step"], r["gradient_window_steps"]) for r in rows}
    if len(windows) != 1:
        raise ValueError("Cannot compare different matrix observation windows")
    start, length = windows.pop()

    def mean(row):
        return row["selected_mean_abs_gradient"]["mean"]

    ordered = sorted(rows, key=mean)
    median = statistics.median(map(mean, rows))
    low10 = [r for r in rows if mean(r) < median / 10]
    low100 = [r for r in rows if mean(r) < median / 100]
    refresh = {r["projection"]: r for r in read_rows(output / "replacements.jsonl") if r["step"] == 50}
    refresh_complete = set(refresh) == set(by_name)
    final = step == 50
    total = sum(r["selected_count"] for r in rows)

    def value(x):
        return "未产生" if x is None else f"{x:.4g}"

    def percent(x):
        return "未产生" if x is None else f"{100*x:.4f}%"

    lines = [
        f"# 各矩阵预算诊断：统计截至第 {step} 步",
        "",
        f"当前证据覆盖 {len(rows)} 个矩阵、{total:,} 个活跃位置；梯度窗口为第 {start}–{step} 步，共 {length} 次更新。",
        "各矩阵预算保持不变。这里要判断的是哪些矩阵值得进一步做预算增减对照，不能仅凭梯度排序确定最优名额。",
        "",
        "**一、已选位置的梯度分布**",
        "",
        "对每个位置先计算窗口内平均绝对梯度 aᵢ = meanₜ(|∂Lₜ/∂Δwᵢ|)，再对该矩阵的 K 个 aᵢ 计算均值和分位数。"
        "取绝对值可避免正负抵消。梯度来自数据并行同步及损失归一化之后、optimizer.step 和梯度裁剪之前；不是 Adam 更新量。",
        f"各矩阵平均绝对梯度的中位数是 {median:.5g}。低于该参考值 10 倍的矩阵有 {len(low10)} 个，低于 100 倍的有 {len(low100)} 个。"
        "这两个阈值仅作筛查，不是已验证的价值判据。",
        f"最大均值来自 `{ordered[-1]['projection']}`（{mean(ordered[-1]):.5g}）；最小来自 `{ordered[0]['projection']}`（{mean(ordered[0]):.5g}）。"
        "极端两端的比值不能说明某一类矩阵普遍低一两个数量级，还需同时看位置分位数和后续窗口。",
        "",
        "| 投影类型 | 矩阵数 | 活跃位置数 | 预算占比 | 矩阵平均绝对梯度的中位数 | 相对增量的中位数 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for kind in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        group = [r for r in rows if r["projection"].split(".")[-1] == kind]
        if not group:
            continue
        count = sum(r["selected_count"] for r in group)
        ratios = [r["delta_to_selected_base_l2"] for r in group if r["delta_to_selected_base_l2"] is not None]
        lines.append(
            f"| {kind} | {len(group)} | {count:,} | {percent(count/total)} | "
            f"{statistics.median(map(mean,group)):.5g} | {percent(statistics.median(ratios) if ratios else None)} |"
        )
    lines += [
        "",
        "**二、第 50 步矩阵内换点**",
        "",
        (
            "第 50 步全部矩阵换点记录已齐全，数量见下表。"
            if refresh_complete
            else "第 50 步全部矩阵换点记录尚未齐全；未产生的数据不能写成 0 次，也不能解释成没有触发门槛。"
        ),
        "每个矩阵最多考察自身预算 5% 的替换。接受条件是候选 Cauchy 梯度上界 > 待替换位置窗口平均绝对梯度的 1.5 倍。"
        "接受比例的分母是候选数量，换出比例的分母是该矩阵 K；两者分别列出。",
        "换点多说明上界筛选频繁接受候选，不能直接证明矩阵缺少名额：候选可能只是替代了选错的位置，上界也可能很松。"
        "换点少且梯度低可作为减预算对照的候选，但也不能单独证明预算过多。",
        "",
        "**三、实际增量及最终结论**",
        "",
        (
            "下面的增量是第 50 步换点前的训练终态；换点后的增量另见 complete-matrix-statistics.csv。"
            if final
            else f"下面是第 {step} 步中间增量，第 50 步训练终态尚未产生。"
        ),
        "相对增量 = ‖ΔW[S]‖₂ / ‖W₀[S]‖₂，其中 S 为当前选中位置。这里读取训练模型中的 BF16 增量；"
        "它不是 FP32 master 参数范数，也不是累积更新路径长度。第 50 步换点会改变 S，新位置从零增量开始，前后快照需结合换点数解释。",
        "Adam 预条件、权重衰减、学习率和梯度方向抵消都会影响增量，梯度小与增量小不能相互替代。",
        (
            "三项记录已齐全，可联合筛选后续预算对照的矩阵；当前实验本身没有验证改变预算会提高奖励。"
            if final and refresh_complete
            else "当前结论：三项证据尚未齐全，不能给出哪些矩阵名额已被浪费、哪些矩阵应该增加名额的结论。"
        ),
        "",
        "**逐矩阵明细**（梯度从低到高；梯度与增量取上述快照，换点字段专指第 50 步）",
        "",
        "| 矩阵 | K | 平均绝对梯度 | 位置 P10 | 位置中位数 | 位置 P90 | ΔW 范数 | 相对增量 | 候选数 | 换点数 | 接受比例 | 换出/K | 候选上界/旧梯度中位数 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ordered:
        grad = row["selected_mean_abs_gradient"]
        swap = refresh.get(row["projection"])
        bound_ratio = (swap.get("bound_to_outgoing_ratio_nonzero") or {}).get("median") if swap else None
        lines.append(
            f"| {row['projection']} | {row['selected_count']:,} | {mean(row):.5g} | {grad['p10']:.5g} | "
            f"{grad['median']:.5g} | {grad['p90']:.5g} | {row['delta_l2']:.5g} | {percent(row['delta_to_selected_base_l2'])} | "
            f"{swap['candidate_count'] if swap else '未产生'} | {swap['accepted'] if swap else '未产生'} | "
            f"{percent(swap['accepted']/swap['candidate_count'] if swap and swap['candidate_count'] else None)} | "
            f"{percent(swap['accepted']/row['selected_count'] if swap else None)} | {value(bound_ratio)} |"
        )
    lines += ["", "梯度窗口在第 50 步刷新时清零；同一窗口内的第 10、20、30 步统计相互重叠，不能当作独立重复实验。", ""]
    lines += [
        "**补充统计：方向一致性与未选候选**",
        "",
        "方向一致性按位置计算 |Σg|/Σ|g|，零分母位置另计；它衡量跨步抵消，不是方差意义上的信噪比。"
        "旧快照无法恢复有符号梯度，缺失值标为未采集。候选分位数属于严格排除已选位置后的 Top-K 上界子集。",
        "",
        "| 矩阵 | 一致性均值 | 一致性中位数 | 梯度加权一致性 | 零梯度位置数 | 候选数 | 候选最大上界 | 候选 Top-100 均值 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in ordered:
        extra = supplementary_columns(row)
        keys = (
            "direction_mean",
            "direction_median",
            "direction_gradient_weighted_ratio",
            "direction_zero_gradient_positions",
            "candidate_count",
            "candidate_max_bound",
            "candidate_top100_mean",
        )
        lines.append(
            "| "
            + row["projection"]
            + " | "
            + " | ".join("未采集" if extra[k] is None else f"{extra[k]:.5g}" for k in keys)
            + " |"
        )
    target = output / "value-analysis.md"
    temporary = target.with_suffix(".md.tmp")
    temporary.write_text("\n".join(lines))
    temporary.replace(target)
    return step


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    deadline = time.monotonic() + 48 * 3600
    while True:
        steps = [render(directory) for directory in args.directories]
        complete = all(
            (directory / "diagnostics/completeness.json").exists()
            and json.loads((directory / "diagnostics/completeness.json").read_text())["state"] == "complete"
            for directory in args.directories
        )
        if not args.watch or complete or time.monotonic() >= deadline:
            break
        time.sleep(30)

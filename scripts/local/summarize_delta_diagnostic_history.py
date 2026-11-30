"""Compare committed matrix snapshots; overlapping windows are not independent."""

import argparse
import csv
import json
from pathlib import Path

from scripts.local.summarize_delta_diagnostics import read_rows


def summarize(directory):
    output = Path(directory) / "diagnostics"
    committed = {(r["step"], r["phase"]): r["projections"] for r in read_rows(output / "snapshots.jsonl")}
    groups = {}
    for row in read_rows(output / "projections.jsonl"):
        key = row["step"], row["phase"]
        if key in committed and row["selected_mean_abs_gradient"] is not None:
            groups.setdefault(key, {})[row["projection"]] = row
    history = []
    previous = None
    for key, projections in sorted(groups.items()):
        if len(projections) != committed[key]:
            continue
        rows = sorted(projections.values(), key=lambda r: (r["selected_mean_abs_gradient"]["mean"], r["projection"]))
        windows = {(r["gradient_window_first_step"], r["gradient_window_steps"]) for r in rows}
        if len(windows) != 1:
            raise ValueError("Matrix statistics have different observation windows")
        start, length = windows.pop()
        means = [r["selected_mean_abs_gradient"]["mean"] for r in rows]
        count = len(rows)
        quartile = max(1, count // 4)
        bottom = {r["projection"] for r in rows[:quartile]}
        top = {r["projection"] for r in rows[-quartile:]}
        record = dict(
            step=key[0],
            phase=key[1],
            window_first_step=start,
            window_steps=length,
            projections=count,
            total_selected=sum(r["selected_count"] for r in rows),
            zero_mean_matrices=sum(value == 0 for value in means),
            mean_max_over_min=means[-1] / means[0] if means[0] > 0 else None,
            mean_p90_over_p10=(
                means[int(0.9 * (count - 1))] / means[int(0.1 * (count - 1))]
                if means[int(0.1 * (count - 1))] > 0
                else None
            ),
            bottom_quartile_overlap_previous=None,
            top_quartile_overlap_previous=None,
            previous_windows_overlap=None,
        )
        if previous is not None:
            prev_record, prev_bottom, prev_top, prev_names = previous
            if prev_names != set(projections):
                raise ValueError("Projection identities changed between snapshots")
            record.update(
                bottom_quartile_overlap_previous=len(bottom & prev_bottom) / quartile,
                top_quartile_overlap_previous=len(top & prev_top) / quartile,
                previous_windows_overlap=start <= prev_record["step"],
            )
        history.append(record)
        previous = record, bottom, top, set(projections)
    if not history:
        return []
    with (output / "history.csv").open("w") as stream:
        writer = csv.DictWriter(stream, list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    (output / "history.json").write_text(
        json.dumps(
            dict(
                snapshots=history,
                windows_may_overlap=True,
                causal_reward_value_measured=False,
                note="Within each 50-step refresh window, snapshots are cumulative and correlated. "
                "Quartile persistence is descriptive, not independent confirmation of budget waste.",
            ),
            indent=2,
        )
        + "\n"
    )
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("directory", type=Path)
    summarize(parser.parse_args().directory)

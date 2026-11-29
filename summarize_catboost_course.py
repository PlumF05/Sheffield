"""Assemble the CatBoost course comparison from the two CatBoost holdout runs."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.evaluation import regression_metrics


ARTIFACTS = Path(__file__).resolve().parent / "artifacts"
LABELS = ["spout_no", "iron", "time"]


def read_predictions(path):
    frame = pd.read_csv(path, dtype={"sample_id": "string"}, float_precision="round_trip")
    ids = frame["sample_id"]
    if frame.empty or ids.isna().any() or ids.str.strip().eq("").any():
        raise ValueError(f"Expected valid sample IDs in {path}")
    return frame.set_index("sample_id", verify_integrity=True)


def align_to(source, reference):
    if len(source) != len(reference) or not reference.index.isin(source.index).all():
        raise ValueError("The runs must have the same holdout IDs")
    aligned = source.loc[reference.index]
    pd.testing.assert_frame_equal(aligned[LABELS], reference[LABELS], check_exact=True)
    return aligned


def summarize(pruning, tuning):
    tuning = align_to(tuning, pruning)
    for actual, expected in (
        (pruning["iron_full"], tuning["iron_D0"]),
        (pruning["iron_pruned"], tuning["iron_D0"]),
        (tuning["time_B8"], pruning["time_pruned"]),
    ):
        np.testing.assert_array_equal(actual.to_numpy(), expected.to_numpy())
    full_time = pruning["time_full"]
    pruned_time = pruning["time_pruned"]
    iron_d0 = tuning["iron_D0"]
    candidates = [
        ("A₀ + B21", "独立训练基线", tuning["iron_A0"], full_time),
        ("C₀ + B21", "仅将铁量改为双目标共享输出", tuning["iron_C0"], full_time),
        ("D₀ + B21", "仅将铁量改为流率辅助输出", iron_d0, full_time),
        ("D₀ + B8", "仅对时长模型做列剪枝", iron_d0, pruned_time),
        ("D★ + B8", "仅对铁量模型调参", tuning["iron_D_star"], pruned_time),
    ]
    rows = []
    for identifier, change, iron, time in candidates:
        iron_metrics = regression_metrics(pruning["iron"], iron)
        time_metrics = regression_metrics(pruning["time"], time)
        mean = (iron_metrics["wmape_pct"] + time_metrics["wmape_pct"]) / 2
        rows.append({
            "model": identifier, "change": change, "n": len(pruning),
            "iron_mae": iron_metrics["mae"], "time_mae": time_metrics["mae"],
            "iron_wmape_pct": iron_metrics["wmape_pct"], "time_wmape_pct": time_metrics["wmape_pct"],
            "mean_wmape_pct": mean,
        })
    table = pd.DataFrame(rows)
    table["delta_vs_previous_pp"] = table["mean_wmape_pct"].diff()
    table["delta_vs_baseline_pp"] = table["mean_wmape_pct"] - table["mean_wmape_pct"].iloc[0]
    return table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pruning-dir", type=Path, default=ARTIFACTS / "column_pruning")
    parser.add_argument("--tuning-dir", type=Path, default=ARTIFACTS / "catboost_tuning")
    parser.add_argument("--output-dir", type=Path, default=ARTIFACTS / "catboost_course_summary")
    args = parser.parse_args()
    table = summarize(
        read_predictions(args.pruning_dir / "holdout_predictions.csv"),
        read_predictions(args.tuning_dir / "predictions.csv"),
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.output_dir / "course_comparison.csv", index=False)
    lines = ["# CatBoost 课程汇报留出对照", "",
             f"剪枝和调参预测按 {table['n'].iloc[0]} 条留出记录对齐。C₀ + B21 是由已存预测重算的分析组合。", "",
             "| 方案 | 变化 | 铁量 WMAPE | 时长 WMAPE | 平均 WMAPE | 较上一步（百分点） |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for row in table.itertuples(index=False):
        delta = "—" if pd.isna(row.delta_vs_previous_pp) else f"{row.delta_vs_previous_pp:+.6f}"
        lines.append(f"| {row.model} | {row.change} | {row.iron_wmape_pct:.6f}% | "
                     f"{row.time_wmape_pct:.6f}% | {row.mean_wmape_pct:.6f}% | {delta} |")
    lines.extend(["", f"最终组合相对独立基线变化 {table['delta_vs_baseline_pp'].iloc[-1]:+.6f} 个百分点。"])
    (args.output_dir / "course_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Output: {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()

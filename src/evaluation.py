"""Evaluate the three development folds and freeze the two target sources."""

from itertools import product
import json
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager


SOURCES = {"iron": ("A", "C", "D"), "time": ("B", "C", "D")}
LABELS = {"iron": "铁量", "time": "时长"}
COLORS = {"iron": "#1d6687", "time": "#b35e25"}


def regression_metrics(true, pred):
    """Return original-unit MAE and WMAPE in percent (e.g. 3.5)."""
    true = np.asarray(true, dtype=np.float64)
    pred = np.asarray(pred, dtype=np.float64)
    if true.ndim != 1 or not true.size or pred.shape != true.shape:
        raise ValueError("Expected non-empty, aligned one-dimensional arrays")
    if not (np.isfinite(true).all() and np.isfinite(pred).all()):
        raise ValueError("Non-finite target or prediction")
    if (true <= 0).any() or (pred <= 0).any():
        raise ValueError("Iron and duration must be positive in original units")
    error = np.abs(true - pred)
    return {"mae": float(error.mean()), "wmape_pct": float(100 * error.sum() / true.sum())}


def _align(oof, expected_folds):
    if not isinstance(expected_folds, pd.Series):
        raise TypeError("expected_folds must be a Series indexed by development sample_id")
    if expected_folds.index.hasnans or not expected_folds.index.is_unique:
        raise ValueError("Invalid or duplicate development sample_id")
    if set(expected_folds.unique()) != {0, 1, 2}:
        raise ValueError("Only the development folds 0, 1, 2 may be scored")
    required = {"sample_id", "fold", "iron", "time"}
    for target, sources in SOURCES.items():
        required.update(f"{source}_{target}" for source in sources)
    if not oof.columns.is_unique or not required.issubset(oof.columns):
        raise ValueError(f"Missing or duplicate OOF columns: {sorted(required - set(oof.columns))}")
    indexed = oof.set_index("sample_id", verify_integrity=True)
    if (len(indexed) != len(expected_folds) or
            not expected_folds.index.isin(indexed.index).all()):
        raise ValueError("OOF rows must exactly cover development IDs")
    aligned = indexed.loc[expected_folds.index]
    if not np.array_equal(aligned["fold"].to_numpy(), expected_folds.to_numpy()):
        raise ValueError("OOF fold does not match the development split")
    median_fields = {"median_iron", "median_time"} & set(aligned.columns)
    if len(median_fields) == 1:
        raise ValueError("Supply median baselines for both targets or neither")
    return aligned


def _metrics_table(aligned):
    rows = []
    parts = [("all", aligned), *aligned.groupby("fold", sort=True)]
    for fold, frame in parts:
        for target, sources in SOURCES.items():
            if "median_iron" in frame:
                sources = ("median", *sources)
            for source in sources:
                metrics = regression_metrics(frame[target], frame[f"{source}_{target}"])
                rows.append({"fold": fold, "n": len(frame), "target": target,
                             "source": source, **metrics})
    return pd.DataFrame(rows)


def select_sources(wmape_scores: pd.Series) -> dict:
    """Freeze the minimum pooled WMAPE per target, preferring a shared model on ties."""
    minima = {}
    best_scores = {}
    for target, sources in SOURCES.items():
        values = {s: wmape_scores.loc[(target, s)] for s in sources}
        lowest = min(values.values())
        best_scores[target] = lowest
        minima[target] = [s for s in sources if values[s] == lowest]
    # Restrict to exact minima before considering how many models are required.
    pairs = product(minima["iron"], minima["time"])
    iron, time = min(pairs, key=lambda pair: pair[0] != pair[1])
    return {"iron_source": iron, "time_source": time,
            "mean_wmape_pct": float((best_scores["iron"] + best_scores["time"]) / 2)}


def _candidate_table(pooled, iron_source, time_source):
    rows = []
    for name, iron, time in [("independent", "A", "B"), ("joint", "C", "C"),
                             ("auxiliary", "D", "D"), ("selected", iron_source, time_source)]:
        i = pooled.loc[("iron", iron), "wmape_pct"]
        t = pooled.loc[("time", time), "wmape_pct"]
        rows.append({"candidate": name, "iron_source": iron, "time_source": time,
                     "iron_wmape_pct": i, "time_wmape_pct": t, "mean_wmape_pct": (i + t) / 2})
    return pd.DataFrame(rows)


def _delta_table(metrics):
    rows = []
    for fold, part in metrics.groupby("fold", sort=False):
        values = part.set_index(["target", "source"])["wmape_pct"]
        for target, sources in SOURCES.items():
            for name, before, after in [("joint", sources[0], "C"), ("auxiliary", "C", "D")]:
                diff = values[target, after] - values[target, before]
                rows.append({"fold": fold, "target": target, "comparison": name,
                             "before": before, "after": after, "delta_pp": diff})
    return pd.DataFrame(rows)


def _plot(deltas, candidates, output):
    fonts = {font.name for font in fontManager.ttflist}
    family = next((s for s in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei") if s in fonts), None)
    zh = family is not None
    with rc_context({"font.family": family or "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 11}):
        fig = Figure(figsize=(8.4, 3.7), layout="constrained")
        axes = fig.subplots(1, 2, sharey=True)
        for ax, name, title in zip(axes, ["joint", "auxiliary"],
                                   ["共享 − 独立", "辅助 − 共享"] if zh else ["Joint − independent", "Auxiliary − joint"]):
            for target, offset, marker in [("iron", -0.08, "o"), ("time", 0.08, "s")]:
                subset = deltas.loc[(deltas["fold"] != "all") & (deltas["target"] == target)
                                    & (deltas["comparison"] == name)]
                x = subset["fold"].to_numpy(dtype=float) + 1 + offset
                y = subset["delta_pp"].to_numpy()
                ax.vlines(x, 0, y, color=COLORS[target], linewidth=2)
                ax.scatter(x, y, marker=marker, color=COLORS[target], label=LABELS[target] if zh else target)
            ax.set_title(title)
            ax.set_xticks([1, 2, 3])
            ax.set_xlabel("开发集验证折" if zh else "Development fold")
            ax.grid(axis="y", alpha=.18)
            ax.axhline(0, color="#495667", linewidth=1)
            ax.set_xlim(.55, 3.45)
        axes[0].set_ylabel("WMAPE 变化（百分点）" if zh else "Change in WMAPE (percentage points)")
        axes[1].legend(frameon=False, loc="best")
        fig.suptitle("各折误差变化，零线下方表示改善" if zh else "Changes in fold error (lower is better)")
        fig.savefig(output / "fold_deltas.png", dpi=180)

        fig = Figure(figsize=(9, 3.6), layout="constrained")
        axes = fig.subplots(1, 3, sharey=True)
        y_positions = np.arange(len(candidates))
        names = ["独立", "共享", "流率辅助", "获选组合"] if zh else list(candidates["candidate"])
        labels = [f"{label} ({row.iron_source}+{row.time_source})"
                  for label, row in zip(names, candidates.itertuples())]
        titles = ["铁量", "时长", "两项均值"] if zh else ["Iron", "Duration", "Mean"]
        for ax, key, title in zip(axes, ["iron_wmape_pct", "time_wmape_pct", "mean_wmape_pct"], titles):
            values = candidates[key].to_numpy()
            ax.scatter(values, y_positions, color=["#65737a"] * 3 + ["#187760"], zorder=3)
            for x, y in zip(values, y_positions):
                ax.annotate(f"{x:.4f}", (x, y), xytext=(5, 0), textcoords="offset points",
                            va="center", fontsize=9)
            spread = max(float(np.ptp(values)), 0.01)
            ax.set_xlim(values.min() - .15 * spread, values.max() + .65 * spread)
            ax.set_xlabel("WMAPE (%)")
            ax.ticklabel_format(useOffset=False, axis="x")
            ax.locator_params(axis="x", nbins=4)
            ax.set_title(title)
            ax.grid(axis="y", alpha=.18)
        axes[0].set_yticks(y_positions, labels)
        axes[0].set_ylim(3.5, -.5)
        fig.suptitle("开发集折外误差，越低越好" if zh else "Pooled development OOF errors (lower is better)")
        fig.savefig(output / "candidate_comparison.png", dpi=180)


def _write_report(output, metrics, candidates, deltas):
    chosen = candidates.iloc[-1]
    lines = ["# CatBoost 第一阶段开发集结果", "",
             f"按未四舍五入的折外 WMAPE，铁量选 {chosen.iron_source}，时长选 {chosen.time_source}。"
             f"两项目标平均 WMAPE 为 {chosen.mean_wmape_pct:.6f}%。", "",
             "## 独立预测、联合预测与辅助监督", "",
             "MAE 在各目标原单位上计算。整体 WMAPE 用全部开发集折外样本的绝对误差总和除以真实值总和，再乘 100%。",
             "", "| 目标 | 训练配置 | MAE | WMAPE（%） |", "|---|---|---:|---:|"]
    display = {"A": "A 独立铁量", "B": "B 独立时长", "C": "C 共享",
               "D": "D 流率辅助", "median": "训练折中位数"}
    for row in metrics.loc[metrics["fold"] == "all"].itertuples():
        lines.append(f"| {LABELS[row.target]} | {display[row.source]} | {row.mae:.6f} | {row.wmape_pct:.6f} |")
    lines += ["", "## 目标共享和流率辅助的影响", ""]
    for name, label in [("joint", "共享相对独立"), ("auxiliary", "流率辅助相对共享")]:
        results = []
        for target in SOURCES:
            rows = deltas.loc[(deltas["comparison"] == name) & (deltas["target"] == target)]
            diff = rows.loc[rows["fold"] == "all", "delta_pp"].item()
            better = (rows.loc[rows["fold"] != "all", "delta_pp"] < 0).sum()
            results.append(f"{LABELS[target]}变化 {diff:+.6f} 个百分点，{better}/3 折改善")
        lines.append(f"- {label}，" + "，".join(results) + "。")
    lines += ["", "![三折配对误差变化](fold_deltas.png)", "",
              "## 分目标选择", "",
              "| 方案 | 铁量来源 | 时长来源 | 铁量 WMAPE（%） | 时长 WMAPE（%） | 均值（%） |",
              "|---|---|---|---:|---:|---:|"]
    for row, name in zip(candidates.itertuples(), ["独立预测", "联合预测", "流率辅助", "获选组合"]):
        lines.append(f"| {name} | {row.iron_source} | {row.time_source} | {row.iron_wmape_pct:.6f} | "
                     f"{row.time_wmape_pct:.6f} | {row.mean_wmape_pct:.6f} |")
    lines += ["", "![开发集组合误差](candidate_comparison.png)", "",
              "按目标选择折外误差最低的来源，在用于选择的开发集上自然能达到九种允许组合中的最低平均误差。"
              "后续使用相同来源评价留出集，才能判断这次选择能否推广。"]
    (output / "stage1_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def evaluate_stage1(oof: pd.DataFrame, expected_folds: pd.Series, output_dir: Path) -> dict:
    """Score a complete development OOF matrix using an independently saved ID/fold map."""
    aligned = _align(oof, expected_folds)
    metrics = _metrics_table(aligned)
    pooled = metrics.loc[metrics["fold"] == "all"].set_index(["target", "source"])
    selected = select_sources(pooled["wmape_pct"])
    candidates = _candidate_table(pooled, selected["iron_source"], selected["time_source"])
    deltas = _delta_table(metrics)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    for filename, table in [("model_metrics.csv", metrics), ("candidate_metrics.csv", candidates),
                            ("fold_deltas.csv", deltas)]:
        table.to_csv(output / filename, index=False)
    _plot(deltas, candidates, output)
    _write_report(output, metrics, candidates, deltas)
    (output / "selection.json").write_text(json.dumps(selected, indent=2) + "\n", encoding="utf-8")
    return selected

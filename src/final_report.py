"""Compare fixed target designs on the same set of evaluation samples."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager

from src.evaluation import LABELS, SOURCES, regression_metrics


CANDIDATE_NAMES = {
    "independent": "独立预测",
    "joint": "双目标共享",
    "auxiliary": "流率辅助",
    "selected": "CatBoost 冻结组合",
    "realmlp": "RealMLP 同配方",
}
COMPARISONS = {
    "joint_vs_independent": ("independent", "joint", "共享相对独立"),
    "auxiliary_vs_joint": ("joint", "auxiliary", "流率辅助相对共享"),
    "selected_vs_independent": ("independent", "selected", "冻结组合相对独立"),
    "realmlp_vs_selected": ("selected", "realmlp", "RealMLP 相对 CatBoost 同配方"),
}
BOOTSTRAP_COMPARISONS = ("selected_vs_independent", "realmlp_vs_selected")
BOOTSTRAP_DRAWS = 20_000
BOOTSTRAP_SEED = 42
BOOTSTRAP_BATCH_SIZE = 256


def _summarize(frame, candidates):
    rows = []
    for candidate, sources in candidates.items():
        row = {"candidate": candidate, "n": len(frame)}
        for target, source in zip(SOURCES, sources):
            row[f"{target}_source"] = source
            metrics = regression_metrics(frame[target], frame[f"{source}_{target}"])
            row.update({f"{target}_{key}": value for key, value in metrics.items()})
        row["mean_wmape_pct"] = (row["iron_wmape_pct"] + row["time_wmape_pct"]) / 2
        rows.append(row)
    return pd.DataFrame(rows).set_index("candidate")


def _absolute_error_delta(frame, target, before, after):
    y = frame[target].to_numpy(dtype=float)
    before_pred = frame[f"{before}_{target}"].to_numpy(dtype=float)
    after_pred = frame[f"{after}_{target}"].to_numpy(dtype=float)
    return np.abs(y - after_pred) - np.abs(y - before_pred)


def _paired_metrics(frame, candidates, metrics):
    rows = []
    for name, (before, after, _) in COMPARISONS.items():
        for j, target in enumerate(SOURCES):
            y = frame[target].to_numpy(dtype=float)
            delta = _absolute_error_delta(frame, target, candidates[before][j], candidates[after][j])
            delta_pp = 100 * delta.sum() / y.sum()
            reported_pp = metrics.loc[after, f"{target}_wmape_pct"] - metrics.loc[before, f"{target}_wmape_pct"]
            np.testing.assert_allclose(delta_pp, reported_pp, rtol=1e-12, atol=1e-12)
            rows.append({
                "comparison": name, "target": target,
                "delta_mae": delta.mean(), "delta_wmape_pp": delta_pp,
                "improved_n": (delta < 0).sum(), "worse_n": (delta > 0).sum(),
                "equal_n": (delta == 0).sum(),
            })
    return pd.DataFrame(rows)


def _bootstrap_uncertainty(frame, candidates, paired):
    """Resample matched rows within each spout and preserve observed stratum sizes."""
    grouped = tuple(frame.groupby("spout_no", sort=True).indices.values())
    truth = frame[list(SOURCES)].to_numpy(dtype=float)
    changes = []
    for comparison in BOOTSTRAP_COMPARISONS:
        before, after, _ = COMPARISONS[comparison]
        changes.append(np.column_stack([
            _absolute_error_delta(frame, target, a, b)
            for target, a, b in zip(SOURCES, candidates[before], candidates[after])
        ]))
    deltas = np.stack(changes, axis=1)
    draws = np.empty((BOOTSTRAP_DRAWS, len(BOOTSTRAP_COMPARISONS), len(SOURCES) + 1))
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    for start in range(0, BOOTSTRAP_DRAWS, BOOTSTRAP_BATCH_SIZE):
        batch = draws[start:start + BOOTSTRAP_BATCH_SIZE]
        indices = np.concatenate(
            [rng.choice(rows, size=(len(batch), len(rows)), replace=True) for rows in grouped], axis=1
        )
        numerator = deltas[indices].sum(axis=1)
        denominator = truth[indices].sum(axis=1)
        by_target = 100 * numerator / denominator[:, None, :]
        batch[:, :, :-1] = by_target
        batch[:, :, -1] = by_target.mean(axis=2)

    bounds = np.quantile(draws, [0.025, 0.975], axis=0)
    points = paired.set_index(["comparison", "target"])["delta_wmape_pp"]
    rows = []
    for i, comparison in enumerate(BOOTSTRAP_COMPARISONS):
        target_points = [points.loc[(comparison, target)] for target in SOURCES]
        for j, (target, point) in enumerate(zip([*SOURCES, "mean"], [*target_points, np.mean(target_points)])):
            rows.append({"comparison": comparison, "target": target, "delta_wmape_pp": point,
                         "lower_95_pp": bounds[0, i, j], "upper_95_pp": bounds[1, i, j],
                         "draws": BOOTSTRAP_DRAWS, "seed": BOOTSTRAP_SEED})
    return pd.DataFrame(rows)


def _plot(metrics, output, smoke):
    available = {font.name for font in fontManager.ttflist}
    family = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
                   if name in available), None)
    labels = [CANDIDATE_NAMES[name] for name in metrics.index] if family else list(metrics.index)
    y = np.arange(len(metrics))
    values = metrics["mean_wmape_pct"].to_numpy()
    with rc_context({"font.family": family or "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 11}):
        fig = Figure(figsize=(8.4, 3.6), layout="constrained")
        ax = fig.subplots()
        ax.scatter(values, y, color=["#65737a"] * 3 + ["#187760", "#1d6687"], zorder=3)
        for value, position in zip(values, y):
            ax.annotate(f"{value:.4f}", (value, position), xytext=(6, 0), textcoords="offset points",
                        va="center")
        span = max(float(np.ptp(values)), 0.02)
        ax.set_xlim(values.min() - 0.18 * span, values.max() + 0.5 * span)
        ax.set_yticks(y, labels)
        ax.set_ylim(len(y) - 0.5, -0.5)
        ax.set_xlabel("两项目标平均 WMAPE（%）" if family else "Mean WMAPE (%)")
        ax.ticklabel_format(useOffset=False, axis="x")
        ax.grid(axis="x", alpha=.18)
        if family:
            title = "开发折短流程检查" if smoke else "最终留出集预测误差"
        else:
            title = "Development-fold smoke check" if smoke else "Final holdout errors"
        ax.set_title(title)
        fig.savefig(output / "final_comparison.png", dpi=180)


def _write_markdown(output, metrics, paired, iron_source, time_source, smoke, uncertainty):
    comparison_set = "开发集第 0 折短流程检查" if smoke else "最终留出集"
    lines = [
        f"# {comparison_set}结果",
        "",
        f"评价样本共 {metrics['n'].iloc[0]} 条。CatBoost 冻结组合和 RealMLP 使用同一目标方案，"
        f"铁量由配置 {iron_source} 给出，时长由配置 {time_source} 给出。",
        "",
        "| 方案 | 铁量 MAE | 时长 MAE | 铁量 WMAPE（%） | 时长 WMAPE（%） | 两项平均（%） |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for name, row in metrics.iterrows():
        lines.append(
            f"| {CANDIDATE_NAMES[name]} | {row.iron_mae:.6f} | {row.time_mae:.6f} | "
            f"{row.iron_wmape_pct:.6f} | {row.time_wmape_pct:.6f} | {row.mean_wmape_pct:.6f} |"
        )
    lines.extend(["", "![两项目标平均 WMAPE 对比](final_comparison.png)", "",
                  "## 同一炉次的配对误差", "",
                  "差值按后一方案减去前一方案计算。负值表示 WMAPE 降低。样本数按该炉次的绝对误差判断。",
                  "", "| 对照 | 目标 | WMAPE 差值（百分点） | 改善 | 变差 | 持平 |",
                  "| --- | --- | ---: | ---: | ---: | ---: |"])
    for row in paired.itertuples(index=False):
        lines.append(
            f"| {COMPARISONS[row.comparison][2]} | {LABELS[row.target]} | {row.delta_wmape_pp:+.6f} | "
            f"{row.improved_n} | {row.worse_n} | {row.equal_n} |"
        )
    lines.extend(["", "各铁口的样本量和误差见 [分铁口指标](final_by_spout.csv)。整体指标按全部样本计算。", ""])
    if smoke:
        lines.append("本次数字仅用于检查训练、预测和报告流程。")
    else:
        lines.extend([
            "## 留出误差差值的波动", "",
            f"固定已训练的模型，在每个铁口内按炉次有放回地配对重采样 {BOOTSTRAP_DRAWS:,} 次。"
            "每次先分别重算两项目标的 WMAPE 差值，再取两项目标的均值。"
            "95% 区间取重采样结果的第 2.5 与第 97.5 百分位。", "",
            "| 对照 | 平均 WMAPE 差值（百分点） | 95% 区间（百分点） |",
            "| --- | ---: | ---: |",
        ])
        mean_intervals = uncertainty.loc[uncertainty["target"] == "mean"]
        interpretation = []
        for row in mean_intervals.itertuples(index=False):
            label = COMPARISONS[row.comparison][2]
            lines.append(
                f"| {label} | {row.delta_wmape_pp:+.6f} | "
                f"[{row.lower_95_pp:+.6f}, {row.upper_95_pp:+.6f}] |"
            )
            if row.upper_95_pp < 0:
                meaning = "区间整体低于零，重采样支持平均误差下降"
            elif row.lower_95_pp > 0:
                meaning = "区间整体高于零，重采样支持平均误差上升"
            elif row.lower_95_pp == row.upper_95_pp == 0:
                meaning = "重采样差值均为零"
            else:
                meaning = "区间包含零，误差变化方向对样本抽取有一定敏感性"
            interpretation.append(f"- {label}，{meaning}。")
        lines.extend([
            "", *interpretation, "",
            "区间描述已知铁口的炉次抽样波动。模型重新训练、跨铁口和跨生产时期的表现需另行验证。",
            "", "各目标的区间见 [配对重采样结果](final_uncertainty.csv)。",
        ])
    (output / "final_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def write_final_report(frame, iron_source, time_source, output_dir, *, smoke=False):
    """Score aligned predictions, write the tables and return metrics by candidate."""
    if iron_source not in SOURCES["iron"] or time_source not in SOURCES["time"]:
        raise ValueError("Frozen source does not predict its selected target")
    candidates = {
        "independent": ("A", "B"), "joint": ("C", "C"), "auxiliary": ("D", "D"),
        "selected": (iron_source, time_source), "realmlp": ("realmlp", "realmlp"),
    }
    required = {"sample_id", "spout_no", *SOURCES}
    required.update(f"{source}_{target}" for pair in candidates.values() for target, source in zip(SOURCES, pair))
    missing = required - set(frame)
    if not frame.columns.is_unique or missing:
        raise ValueError(f"Missing or duplicate evaluation columns: {sorted(missing)}")
    ids = frame["sample_id"].astype("string")
    if frame.empty or ids.isna().any() or ids.str.strip().eq("").any() or ids.duplicated().any():
        raise ValueError("Evaluation sample IDs must be non-empty and unique")
    if frame["spout_no"].isna().any():
        raise ValueError("Evaluation rows require a spout number")

    metrics = _summarize(frame, candidates)
    paired = _paired_metrics(frame, candidates, metrics)
    uncertainty = None if smoke else _bootstrap_uncertainty(frame, candidates, paired)
    by_spout = pd.concat({spout: _summarize(part, candidates)
                          for spout, part in frame.groupby("spout_no", sort=True)},
                         names=["spout_no"])
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(output / "final_metrics.csv")
    paired.to_csv(output / "final_paired_metrics.csv", index=False)
    by_spout.to_csv(output / "final_by_spout.csv")
    if uncertainty is not None:
        uncertainty.to_csv(output / "final_uncertainty.csv", index=False)
    _plot(metrics, output, smoke)
    _write_markdown(output, metrics, paired, iron_source, time_source, smoke, uncertainty)
    return metrics.to_dict(orient="index")

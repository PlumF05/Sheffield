"""Summarize matched CatBoost tuning contrasts for the course report."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.figure import Figure
from matplotlib.font_manager import fontManager

from src.evaluation import regression_metrics


MAIN_MODELS = ("A0", "A_star", "D0", "D_star")
OPTIONAL_MODELS = ("C0", "D_at_A_star")
DISPLAY = {"A0": "A₀", "A_star": "A★", "C0": "C₀",
           "D0": "D₀", "D_star": "D★", "D_at_A_star": "D（A★ 参数）"}
CONTRASTS = (
    ("A0", "A_star", "独立模型的调参收益"),
    ("A0", "D0", "固定参数的目标设计收益"),
    ("D0", "A_star", "调参后的 A 相对固定参数的 D"),
    ("D0", "D_star", "流率辅助模型的调参收益"),
    ("A_star", "D_star", "两组调参后的比较"),
    ("A_star", "D_at_A_star", "使用 A★ 参数时的目标设计收益"),
    ("A0", "C0", "固定参数的双目标共享收益"),
    ("C0", "D0", "固定参数的流率辅助收益"),
)


def _holdout_metrics(frame, models):
    rows = []
    time_wmape = None
    if "time_B8" in frame:
        time_wmape = regression_metrics(frame["time"], frame["time_B8"])["wmape_pct"]
    for model in models:
        metrics = regression_metrics(frame["iron"], frame[f"iron_{model}"])
        row = {"model": model, "n": len(frame), "iron_mae": metrics["mae"],
               "iron_wmape_pct": metrics["wmape_pct"]}
        if time_wmape is not None:
            row["time_wmape_pct"] = time_wmape
            row["mean_wmape_pct"] = (metrics["wmape_pct"] + time_wmape) / 2
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_holdout(frame, metrics, *, smoke):
    truth = frame["iron"].to_numpy(dtype=float)
    errors = {m: np.abs(truth - frame[f"iron_{m}"].to_numpy(dtype=float)) for m in metrics.index}
    rows, differences = [], []
    for before, after, label in CONTRASTS:
        if before not in errors or after not in errors:
            continue
        delta = errors[after] - errors[before]
        delta_wmape = 100 * delta.sum() / truth.sum()
        expected = metrics.loc[after, "iron_wmape_pct"] - metrics.loc[before, "iron_wmape_pct"]
        np.testing.assert_allclose(delta_wmape, expected, atol=1e-12, rtol=1e-12)
        rows.append({"before": before, "after": after, "comparison": label, "delta_wmape_pp": delta_wmape,
                     "delta_mae": delta.mean(), "improved_n": (delta < 0).sum(),
                     "worse_n": (delta > 0).sum(), "equal_n": (delta == 0).sum()})
        differences.append(delta)
    table = pd.DataFrame(rows)
    if not smoke:
        # Give every comparison the same resampled rows and hold stratum sizes fixed.
        groups = list(frame.groupby("spout_no", sort=True).indices.values())
        delta_matrix = np.column_stack(differences)
        rng = np.random.default_rng(42)
        draws = np.empty((20_000, len(rows)))
        for start in range(0, len(draws), 256):
            batch = draws[start:start + 256]
            positions = np.concatenate(
                [rng.choice(group, size=(len(batch), len(group))) for group in groups], axis=1)
            batch[:] = 100 * delta_matrix[positions].sum(axis=1) / truth[positions].sum(axis=1)[:, None]
        table["lower_95_pp"], table["upper_95_pp"] = np.quantile(draws, (0.025, 0.975), axis=0)
    return table


def _plot(metrics, path, *, smoke):
    available = {font.name for font in fontManager.ttflist}
    family = next((name for name in ("Microsoft YaHei", "Noto Sans CJK SC", "SimHei")
                   if name in available), None)
    with rc_context({"font.family": family or "DejaVu Sans", "axes.spines.top": False,
                     "axes.spines.right": False, "font.size": 11}):
        figure = Figure(figsize=(8, 3.5), layout="constrained")
        ax = figure.subplots()
        selected = metrics.loc[list(MAIN_MODELS), "iron_wmape_pct"]
        gap = max(selected.max() - selected.min(), 0.015)
        lines = (("#285D7D", "独立铁量" if family else "Independent"),
                 ("#B45A2A", "流率辅助" if family else "Rate auxiliary"))
        for y, ((color, label), (base, tuned)) in enumerate(zip(lines, (MAIN_MODELS[:2], MAIN_MODELS[2:]))):
            values = selected.loc[[base, tuned]]
            ax.plot(values, [y, y], color=color, alpha=0.7, lw=2)
            ax.scatter(values.iloc[0], y, edgecolor=color, facecolor="white", s=85, zorder=3)
            ax.scatter(values.iloc[1], y, color=color, marker="D", s=58, zorder=4)
            ax.annotate(f"${base[0]}_0$  {values.iloc[0]:.4f}", (values.iloc[0], y),
                        xytext=(0, 12), textcoords="offset points", ha="center", va="bottom")
            ax.annotate(f"{DISPLAY[tuned]}  {values.iloc[1]:.4f}", (values.iloc[1], y),
                        xytext=(0, -12), textcoords="offset points", ha="center", va="top")
            ax.text(-0.02, y, label, ha="right", va="center", transform=ax.get_yaxis_transform())
        ax.set_yticks([])
        ax.set_ylim(1.55, -0.55)
        ax.set_xlim(selected.min() - gap * 0.24, selected.max() + gap * 0.24)
        ax.grid(axis="x", alpha=0.2)
        ax.set_xlabel("铁量 WMAPE（%）" if family else "Iron WMAPE (%)")
        ax.ticklabel_format(useOffset=False, axis="x")
        title = "开发折短流程检查" if smoke else "铁量预测的留出集对照"
        ax.set_title(title if family else ("Development smoke check" if smoke else "Iron prediction on the holdout set"))
        figure.savefig(path, dpi=180)


def _development_table(results):
    rows = []
    for seed, run in results["development"].items():
        for model, metrics in run.items():
            rows.append({"seed": seed, "model": model, "fold": "all", "iron_mae": metrics["mae"],
                         "iron_wmape_pct": metrics["wmape_pct"]})
            rows.extend({"seed": seed, "model": model, "fold": fold["fold"], "iron_mae": fold["mae"],
                         "iron_wmape_pct": fold["wmape_pct"]} for fold in metrics["folds"])
    return pd.DataFrame(rows)


def _report_text(results, holdout, metrics, contrasts):
    smoke = results["smoke"]
    title = "开发折短流程检查" if smoke else "CatBoost 调参与目标设计对照结果"
    scope = "短流程使用开发折。下表用于检查报告路径。" if smoke else (
        f"最终留出集共 {len(holdout)} 条记录。选参和换折复核均使用开发数据。")
    lines = [f"# {title}", "", scope, "", "## 开发集选参结果", "",
             "| 取值 | 树深 | 学习率 | 迭代数 | 叶节点 L2 | 选参折外铁量 WMAPE |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for family, selected in results["selected"].items():
        settings = selected["params"]
        lines.append(f"| {family}★ | {settings['depth']} | {settings['learning_rate']} | "
                     f"{settings['iterations']} | {settings['l2_leaf_reg']} | {selected['wmape_pct']:.6f}% |")

    if not smoke:
        lines += ["", "## 开发集换折复核", "",
                  "| 对照 | 初筛差值（百分点） | 初筛改善折 | 换折差值（百分点） | 换折改善折 | 稳定性门槛 |",
                  "| --- | ---: | ---: | ---: | ---: | --- |"]
        for group in ("A", "D"):
            cells = []
            for seed in ("42", "99"):
                dev = results["development"][seed]
                base, tuned = dev[group + "0"], dev[group + "_star"]
                delta = tuned["wmape_pct"] - base["wmape_pct"]
                paired_folds = list(zip(base["folds"], tuned["folds"], strict=True))
                if any(x["fold"] != y["fold"] for x, y in paired_folds):
                    raise ValueError("Development folds differ between two configurations")
                better = sum(y["wmape_pct"] < x["wmape_pct"] for x, y in paired_folds)
                cells.extend((f"{delta:+.6f}", f"{better}/{len(paired_folds)}"))
            passed = "通过" if results["stable"][group] else "未通过"
            lines.append(f"| {group}★ 相对 {group}₀ | " + " | ".join([*cells, passed]) + " |")

    lines += ["", "## 配对评价", "",
              "| 组别 | 铁量 MAE | 铁量 WMAPE | 同用 8 列 B 时的平均 WMAPE |",
              "| --- | ---: | ---: | ---: |"]
    for name, row in metrics.iterrows():
        mean = f"{row.mean_wmape_pct:.6f}%" if "mean_wmape_pct" in row else "—"
        lines.append(f"| {DISPLAY[name]} | {row.iron_mae:.6f} | {row.iron_wmape_pct:.6f}% | {mean} |")
    lines += ["", "![铁量 WMAPE 对照](tuning_comparison.png)", "",
              "以下差值按后一组的 WMAPE 减去前一组计算。负值表示误差下降。", "",
              "| 对照 | 变化含义 | WMAPE 差值（百分点） | 95% 区间（百分点） | 改善炉次 |",
              "| --- | --- | ---: | ---: | ---: |"]
    for row in contrasts.itertuples(index=False):
        interval = "—" if smoke else f"[{row.lower_95_pp:+.6f}, {row.upper_95_pp:+.6f}]"
        lines.append(f"| {DISPLAY[row.after]} 相对 {DISPLAY[row.before]} | {row.comparison} | "
                     f"{row.delta_wmape_pp:+.6f} | {interval} | {row.improved_n}/{len(holdout)} |")

    if not smoke:
        lines += ["", "## 结论", ""]
        for before, after, label in (CONTRASTS[2], CONTRASTS[4], CONTRASTS[5]):
            change = contrasts.loc[
                (contrasts["before"] == before) & (contrasts["after"] == after), "delta_wmape_pp"]
            if change.empty:
                continue
            diff = change.item()
            description = ("持平" if diff == 0
                           else f"{'下降' if diff < 0 else '上升'} {abs(diff):.6f} 个百分点")
            lines.append(f"- {label}，留出铁量 WMAPE {description}。")
        lines += ["", "95% 区间由各铁口内按配对炉次重采样 20,000 次得到，描述当前固定预测在留出样本上的抽样波动。"
                  "开发集两种划分使用相同样本，复核用于检查折划分的敏感性。"]
    return "\n".join(lines) + "\n"


def write_report(out: Path, results: dict, holdout: pd.DataFrame):
    """Write development, holdout, and paired comparison artifacts."""
    required = {"sample_id", "spout_no", "iron", *(f"iron_{model}" for model in MAIN_MODELS)}
    missing = required - set(holdout)
    if missing or not holdout.columns.is_unique:
        raise ValueError(f"Missing or duplicate evaluation columns: {sorted(missing)}")
    ids = holdout["sample_id"].astype("string")
    if holdout.empty or ids.isna().any() or ids.str.strip().eq("").any() or ids.duplicated().any():
        raise ValueError("Expected unique, nonempty sample IDs")
    if holdout["spout_no"].isna().any():
        raise ValueError("Expected a spout number for each evaluation row")
    if "time_B8" in holdout and "time" not in holdout:
        raise ValueError("Both time and time_B8 are required to score the fixed time branch")

    models = (*MAIN_MODELS, *(m for m in OPTIONAL_MODELS if f"iron_{m}" in holdout))
    metrics = _holdout_metrics(holdout, models).set_index("model")
    contrasts = _paired_holdout(holdout, metrics, smoke=results["smoke"])
    by_spout = pd.concat({spout: _holdout_metrics(frame, models).set_index("model")
                          for spout, frame in holdout.groupby("spout_no", sort=True)}, names=["spout_no"])
    text = _report_text(results, holdout, metrics, contrasts)
    out.mkdir(parents=True, exist_ok=True)
    _development_table(results).to_csv(out / "development_metrics.csv", index=False)
    metrics.to_csv(out / "holdout_metrics.csv")
    contrasts.to_csv(out / "contrasts.csv", index=False)
    by_spout.to_csv(out / "by_spout.csv")
    _plot(metrics, out / "tuning_comparison.png", smoke=results["smoke"])
    (out / "tuning_report.md").write_text(text, encoding="utf-8")
    return metrics.to_dict(orient="index")

"""Evaluate optional CatBoost feature pruning without changing the frozen D+B experiment."""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.catboost_models import CATBOOST_ITERATIONS, fit_model, load_model
from src.data import FEATURE_COLUMNS, TARGET_COLUMNS, fit_feature_medians, transform_features
from src.evaluation import regression_metrics
from src.protocol import OUTPUT_COLUMNS, ROOT, digest, load_protocol, predict_checked, write_json


CANDIDATES = {"iron": (12, 18), "time": (8, 18)}
RANK_CONFIG = {"iron": "A", "time": "B"}
RAW_TARGET = {target: raw for raw, target in OUTPUT_COLUMNS.items()}
MIN_GAIN_PP = 0.01
MIN_FOLDS = 2


def retain_columns(importance, count):
    values = np.asarray(importance)
    if values.shape != (len(FEATURE_COLUMNS),) or not np.isfinite(values).all():
        raise ValueError("Expected finite importance per feature in the original order")
    indices = np.sort(np.argsort(-values, kind="stable")[:count])
    return [FEATURE_COLUMNS[j] for j in indices]


def select_columns(target, count, x_train, y_train, iterations, base):
    rank_config = RANK_CONFIG[target]
    ranker = base if base.config == rank_config else fit_model(rank_config, x_train, y_train, iterations=iterations)
    importance = ranker.model.get_feature_importance(type="PredictionValuesChange", thread_count=16)
    return retain_columns(importance, count)


def development_comparison(dev, folds, target, source, count, out, iterations):
    raw = RAW_TARGET[target]
    frames = []
    columns = {}
    for fold in sorted(folds.unique()):
        is_valid = folds.eq(fold)
        train, valid = dev.loc[~is_valid], dev.loc[is_valid]
        medians = fit_feature_medians(train)
        train_x, valid_x = transform_features(train, medians), transform_features(valid, medians)
        train_y = train[list(TARGET_COLUMNS)]
        base = fit_model(source, train_x, train_y, iterations=iterations)
        kept = select_columns(target, count, train_x, train_y, iterations, base)
        columns[str(fold)] = kept
        reduced = fit_model(source, train_x[kept], train_y, iterations=iterations)
        frames.append(valid[["sample_id", raw]].assign(
            fold=fold, full=base.predict(valid_x)[raw], pruned=reduced.predict(valid_x[kept])[raw],
        ))
    result = pd.concat(frames).loc[dev.index]
    result.to_csv(out.with_suffix(".csv"), index=False)
    saved = pd.read_csv(out.with_suffix(".csv"), dtype={"sample_id": "string"}, float_precision="round_trip")
    pd.testing.assert_series_equal(saved["sample_id"], dev["sample_id"].reset_index(drop=True))
    parts = [("all", saved), *saved.groupby("fold")]
    metrics = []
    for fold, part in parts:
        full = regression_metrics(part[raw], part["full"])["wmape_pct"]
        pruned = regression_metrics(part[raw], part["pruned"])["wmape_pct"]
        metrics.append({"fold": fold, "full": full, "pruned": pruned, "delta_pp": pruned - full})
    improved = sum(row["delta_pp"] < 0 for row in metrics[1:])
    payload = {
        "target": target, "retained": count, "fold_metrics": metrics, "features": columns,
        "improved_folds": improved, "qualifies": (len(metrics) == 4 and improved >= MIN_FOLDS
                                                 and metrics[0]["delta_pp"] <= -MIN_GAIN_PP),
    }
    write_json(out.with_suffix(".json"), payload)
    print(f"{out.name} delta_pp={metrics[0]['delta_pp']:+.6f} improved={improved}", flush=True)
    return payload["qualifies"]


def make_confirmation_folds(dev):
    folds = pd.Series(-1, index=dev.index)
    splitter = StratifiedKFold(n_splits=3, shuffle=True, random_state=99)
    for fold, (_, valid) in enumerate(splitter.split(dev, dev["spout_no"])):
        folds.iloc[valid] = fold
    return folds


def evaluate_holdout(dev, holdout, selection, confirmed, out):
    medians = fit_feature_medians(dev)
    write_json(out / "feature_medians.json", medians.to_dict())
    train_x, eval_x = transform_features(dev, medians), transform_features(holdout, medians)
    train_y = dev[list(TARGET_COLUMNS)]
    predictions = holdout[["sample_id", "spout_no", *TARGET_COLUMNS]].rename(columns=OUTPUT_COLUMNS).copy()
    fields = {}
    for target, raw in RAW_TARGET.items():
        source = selection[target + "_source"]
        base = fit_model(source, train_x, train_y)
        base_path = out / "models" / target / "full"
        base.save(base_path)
        full = load_model(base_path).predict(eval_x)[raw]
        pd.testing.assert_series_equal(full, base.predict(eval_x)[raw], check_exact=True)
        predictions[target + "_full"] = full
        predictions[target + "_pruned"] = full
        if target in confirmed:
            kept = select_columns(target, confirmed[target], train_x, train_y, CATBOOST_ITERATIONS, base)
            fields[target] = kept
            reduced = predict_checked(fit_model, load_model, source, train_x[kept], train_y, eval_x[kept],
                                      out / "models" / target / "pruned")
            predictions[target + "_pruned"] = reduced[raw]
    write_json(out / "selected_features.json", fields)
    predictions.to_csv(out / "holdout_predictions.csv", index=False)
    saved = pd.read_csv(out / "holdout_predictions.csv", dtype={"sample_id": "string"}, float_precision="round_trip")
    pd.testing.assert_series_equal(saved["sample_id"], holdout["sample_id"].reset_index(drop=True))
    rows = []
    for partition, frame in [("all", saved), *saved.groupby("spout_no")]:
        for model in ("full", "pruned"):
            values = {t: regression_metrics(frame[t], frame[f"{t}_{model}"])["wmape_pct"] for t in CANDIDATES}
            rows.append({"partition": partition, "n": len(frame), "variant": model, **values,
                         "mean_wmape_pct": (values["iron"] + values["time"]) / 2})
    pd.DataFrame(rows).to_csv(out / "holdout_metrics.csv", index=False)


def run(args, out):
    data, splits, manifest, selection = load_protocol(args.data_dir, args.stage1_dir)
    is_dev = splits["split"].eq("development")
    dev = data.loc[is_dev]
    folds = splits.loc[is_dev, "fold"]
    confirmed = {}
    for target, counts in CANDIDATES.items():
        source = selection[target + "_source"]
        if args.smoke:
            # Check the development path with two trees per fit.
            development_comparison(dev, folds, target, source, counts[0], out / f"smoke_{target}", 2)
            continue
        for count in counts:
            if development_comparison(dev, folds, target, source, count, out / f"seed42_{target}_{count}", CATBOOST_ITERATIONS):
                confirmation = make_confirmation_folds(dev)
                if development_comparison(dev, confirmation, target, source, count,
                                          out / f"seed99_{target}_{count}", CATBOOST_ITERATIONS):
                    confirmed[target] = count
                break
    protocol = {
        "smoke": args.smoke, "data_sha256": manifest["data_sha256"],
        "stage1_selection_sha256": digest(args.stage1_dir / "selection.json"),
        "stage1_split_sha256": manifest["split_sha256"],
        "code_sha256": digest(Path(__file__)), "candidates": CANDIDATES,
        "minimum_gain_pp": MIN_GAIN_PP, "minimum_improved_folds": MIN_FOLDS, "confirmed": confirmed,
    }
    write_json(out / "selection.json", protocol)
    if confirmed:
        evaluate_holdout(dev, data.loc[~is_dev], selection, confirmed, out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="Input CSV directory (default: project data/)")
    parser.add_argument("--stage1-dir", type=Path, default=ROOT / "artifacts" / "stage1")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    name = "column_pruning_smoke" if args.smoke else "column_pruning"
    dest = (args.output_dir or ROOT / "artifacts" / name).resolve()
    if dest.exists():
        parser.error(f"Output directory already exists: {dest}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".pruning-") as temporary:
        work = Path(temporary) / "results"
        work.mkdir()
        run(args, work)
        work.rename(dest)
    print(f"Output: {dest}", flush=True)


if __name__ == "__main__":
    main()

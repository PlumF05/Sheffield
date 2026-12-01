"""Tune A first and D second, then compare the frozen CatBoost configurations."""

import argparse
from importlib.metadata import version
from itertools import product
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from evaluate_column_pruning import make_confirmation_folds
from src.catboost_models import fit_model, load_model
from src.data import TARGET_COLUMNS, fit_feature_medians, transform_features
from src.evaluation import regression_metrics
from src.protocol import ROOT, digest, load_protocol, predict_checked, write_json


BASELINE = {"depth": 6, "learning_rate": 0.05, "iterations": 500, "l2_leaf_reg": 3}
MIN_GAIN_PP = 0.01
MIN_FOLDS = 2


def grid(smoke):
    configs = [{"depth": depth, "learning_rate": lr, "iterations": iterations, "l2_leaf_reg": l2}
               for depth, (lr, iterations), l2 in product((4, 6, 8), ((0.03, 800), (0.05, 500)), (3, 8))]
    if smoke:
        return [{**BASELINE, "iterations": 2}, {**BASELINE, "depth": 4, "iterations": 2}]
    return configs


def prepare_folds(dev, folds):
    prepared = []
    for fold in sorted(folds.unique()):
        valid = folds.eq(fold)
        train, validation = dev.loc[~valid], dev.loc[valid]
        medians = fit_feature_medians(train)
        prepared.append((fold, validation, transform_features(train, medians),
                         transform_features(validation, medians), train[list(TARGET_COLUMNS)]))
    return prepared


def scores(frame, prediction="prediction"):
    def score(part):
        return regression_metrics(part["iron"], part[prediction])

    return {**score(frame), "folds": [{"fold": int(k), **score(part)} for k, part in frame.groupby("fold")]}


def compare_candidate(config, params, data, expected, path, log):
    checkpoint = path.exists()
    if not checkpoint:
        start = perf_counter()
        parts = []
        for fold, valid, train_x, valid_x, train_y in data:
            model = fit_model(config, train_x, train_y, **params)
            prediction = model.predict(valid_x)["tap_iron"]
            parts.append(valid[["sample_id", "tap_iron"]].rename(columns={"tap_iron": "iron"})
                         .assign(fold=fold, prediction=prediction))
        result = pd.concat(parts).loc[expected.index]
        temp = path.with_suffix(".tmp")
        result.to_csv(temp, index=False)
        temp.replace(path)
    result = pd.read_csv(path, dtype={"sample_id": "string"}, float_precision="round_trip")
    pd.testing.assert_series_equal(result["sample_id"], expected["sample_id"].reset_index(drop=True))
    pd.testing.assert_series_equal(result["fold"], expected["fold"].reset_index(drop=True))
    np.testing.assert_allclose(result["iron"], expected["tap_iron"], atol=1e-12, rtol=0)
    measured = scores(result)
    if not checkpoint:
        log(f"{path.stem} WMAPE={measured['wmape_pct']:.6f}% seconds={perf_counter()-start:.2f}")
    return {"params": params, **measured}


def sweep(config, param_grid, baseline, prepared, expected, output, log):
    folder = output / f"grid_{config}"
    folder.mkdir(exist_ok=True)
    cases = [compare_candidate(config, params, prepared, expected, folder / f"{config}_{j:02}.csv", log)
             for j, params in enumerate(param_grid)]
    measured = sorted(cases, key=lambda row: (row["wmape_pct"], row["params"] != baseline))
    write_json(output / f"grid_{config}.json", measured)
    write_json(output / f"selected_{config}.json", measured[0])
    base = next(case for case in cases if case["params"] == baseline)
    return measured[0], base, cases


def stable_vs_baseline(old42, new42, old99, new99):
    for baseline, tuned in ((old42, new42), (old99, new99)):
        improved = sum(t["wmape_pct"] < b["wmape_pct"] for b, t in zip(baseline["folds"], tuned["folds"]))
        if baseline["wmape_pct"] - tuned["wmape_pct"] < MIN_GAIN_PP or improved < MIN_FOLDS:
            return False
    return True


def final_predictions(dev, holdout, models, output, log):
    medians = fit_feature_medians(dev)
    write_json(output / "feature_medians.json", medians.to_dict())
    dev_x, holdout_x = transform_features(dev, medians), transform_features(holdout, medians)
    dev_y = dev[list(TARGET_COLUMNS)]
    result = holdout[["sample_id", "spout_no", "tap_iron", "tap_time_len"]].rename(
        columns={"tap_iron": "iron", "tap_time_len": "time"}).copy()
    cached = {}
    for name, (config, params) in models.items():
        key = (config, tuple(sorted(params.items())))
        if key not in cached:
            prediction = predict_checked(fit_model, load_model, config, dev_x, dev_y, holdout_x,
                                         output / "models" / name, **params)
            cached[key] = prediction["tap_iron"]
            log(f"final={name} saved/reloaded n={len(prediction)}")
        result[f"iron_{name}"] = cached[key]
    return result


def attach_original_time(frame, pruning_dir, stage1, manifest):
    """Reuse the already-frozen B8 duration only after checking the split and labels."""
    if pruning_dir is None:
        return
    meta = json.loads((pruning_dir / "selection.json").read_text(encoding="utf-8"))
    if (meta["confirmed"] != {"time": 8} or meta["data_sha256"] != manifest["data_sha256"]
            or meta["stage1_split_sha256"] != manifest["split_sha256"]
            or meta["stage1_selection_sha256"] != digest(stage1 / "selection.json")):
        raise ValueError("Expected the same split and the already confirmed eight-column time model")
    predictions = pd.read_csv(pruning_dir / "holdout_predictions.csv",
                              dtype={"sample_id": "string"}, float_precision="round_trip")
    pd.testing.assert_series_equal(frame["sample_id"].reset_index(drop=True), predictions["sample_id"])
    np.testing.assert_allclose(frame["time"], predictions["time"], atol=1e-12, rtol=0)
    frame["time_B8"] = predictions["time_pruned"].to_numpy()


def run(args, out):
    def log(line):
        print(line, flush=True)
        with (out / "run.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    data, splits, manifest, _ = load_protocol(args.data_dir, args.stage1_dir)
    is_dev = splits["split"].eq("development")
    dev = data.loc[is_dev].copy()
    folds = splits.loc[is_dev, "fold"]
    param_grid = grid(args.smoke)
    baseline = {**BASELINE, "iterations": 2} if args.smoke else BASELINE
    entrypoints = (Path(__file__).resolve(),
                   ROOT / "evaluate_column_pruning.py", ROOT / "train_stage1.py")
    code = [*entrypoints, *(ROOT / "src" / name for name in (
        "data.py", "catboost_models.py", "evaluation.py", "protocol.py",
    ))]
    protocol = {
        "smoke": args.smoke, "grid": param_grid, "baseline": baseline,
        "stage1_oof_sha256": digest(args.stage1_dir / "oof.csv"),
        "split_sha256": manifest["split_sha256"], "data_sha256": manifest["data_sha256"],
        "code_sha256": {p.relative_to(ROOT).as_posix(): digest(p) for p in code},
        "packages": {k: version(k) for k in ("catboost", "numpy", "pandas", "scikit-learn", "matplotlib")},
        "confirm_seed": 99, "min_gain_pp": MIN_GAIN_PP, "min_improved_folds": MIN_FOLDS,
    }
    if args.pruning_dir is not None and not args.smoke:
        protocol["pruning_sha256"] = {name: digest(args.pruning_dir / name)
                                     for name in ("selection.json", "holdout_predictions.csv")}
    manifest_path = out / "manifest.json"
    if args.resume:
        if json.loads(manifest_path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("Resume parameters, source or Stage 1 inputs changed")
    else:
        write_json(manifest_path, protocol)
    historical = pd.read_csv(args.stage1_dir / "oof.csv", dtype={"sample_id": "string"},
                             float_precision="round_trip")
    pd.testing.assert_series_equal(historical["sample_id"], dev["sample_id"].reset_index(drop=True))
    expected = dev.assign(fold=folds)
    prepared = prepare_folds(dev, folds)

    # Freeze A before fitting the D grid. The fixed D comparison comes from existing OOF.
    a_star, a0, _ = sweep("A", param_grid, baseline, prepared, expected, out, log)
    historical_d = scores(historical, "D_iron")
    write_json(out / "A_first_comparison.json", {
        "A0": a0, "A_star": a_star, "D0_original": historical_d,
        "A_star_minus_D0_pp": a_star["wmape_pct"] - historical_d["wmape_pct"] if not args.smoke else None,
    })
    if not args.smoke:
        log(f"A frozen. A* minus existing D0 = {a_star['wmape_pct']-historical_d['wmape_pct']:+.6f} pp")
    d_star, d0, d_cases = sweep("D", param_grid, baseline, prepared, expected, out, log)
    d_matched = next(row for row in d_cases if row["params"] == a_star["params"])
    models = {"A0": ("A", baseline), "A_star": ("A", a_star["params"]),
              "D0": ("D", baseline), "D_star": ("D", d_star["params"])}
    info42 = {"A0": a0, "A_star": a_star, "C0": scores(historical, "C_iron"),
              "D0": d0, "D_at_A_star": d_matched, "D_star": d_star}
    if not args.smoke:
        for config, row in (("A", a0), ("D", d0)):
            base_csv = out / f"grid_{config}" / f"{config}_{param_grid.index(baseline):02}.csv"
            trial = pd.read_csv(base_csv, float_precision="round_trip")["prediction"]
            np.testing.assert_array_equal(trial, historical[f"{config}_iron"])
            assert row["wmape_pct"] == scores(historical, f"{config}_iron")["wmape_pct"]

    confirm_folds = make_confirmation_folds(dev)
    confirm_prepared = prepare_folds(dev, confirm_folds)
    confirm_expected = dev.assign(fold=confirm_folds)
    confirmation = {}
    reused = {}
    for name, (config, params) in models.items():
        key = (config, tuple(sorted(params.items())))
        if key not in reused:
            reused[key] = compare_candidate(config, params, confirm_prepared, confirm_expected,
                                            out / f"seed99_{name}.csv", log)
        confirmation[name] = reused[key]
    results = {
        "smoke": args.smoke, "selected": {"A": a_star, "D": d_star},
        "development": {"42": info42, "99": confirmation},
        "stable": {
            name: stable_vs_baseline(info42[f"{name}0"], info42[f"{name}_star"],
                                     confirmation[f"{name}0"], confirmation[f"{name}_star"])
            for name in ("A", "D")
        },
    }
    write_json(out / "summary.json", results)
    models.update({"C0": ("C", baseline), "D_at_A_star": ("D", a_star["params"])})
    train, evaluation = (dev.loc[~folds.eq(0)], dev.loc[folds.eq(0)]) if args.smoke else (dev, data.loc[~is_dev])
    final = final_predictions(train, evaluation, models, out, log)
    if not args.smoke:
        attach_original_time(final, args.pruning_dir, args.stage1_dir, manifest)
    final.to_csv(out / "predictions.csv", index=False)
    saved = pd.read_csv(out / "predictions.csv", dtype={"sample_id": "string"}, float_precision="round_trip")
    pd.testing.assert_series_equal(saved["sample_id"], evaluation["sample_id"].reset_index(drop=True))
    from src.tuning_report import write_report
    write_report(out, results, saved)
    write_json(out / "report_manifest.json", {
        "predictions_sha256": digest(out / "predictions.csv"),
        "report_source_sha256": digest(ROOT / "src" / "tuning_report.py"),
    })
    log(f"complete grid_cases={len(param_grid)*2} evaluation_rows={len(saved)} smoke={args.smoke}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data", help="Input CSV directory (default: project data/)")
    parser.add_argument("--stage1-dir", type=Path, default=ROOT / "artifacts" / "stage1")
    parser.add_argument("--pruning-dir", type=Path, help="Optionally reuse frozen B8 duration predictions")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    name = "catboost_tuning_smoke" if args.smoke else "catboost_tuning"
    dest = args.output_dir or ROOT / "artifacts" / name
    if not args.resume:
        dest.mkdir(parents=True)
    run(args, dest)


if __name__ == "__main__":
    main()

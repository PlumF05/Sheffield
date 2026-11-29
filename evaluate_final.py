"""Fit the frozen target scheme and compare it on the reserved samples."""

import argparse
from datetime import datetime, timezone
from importlib.metadata import version
import json
from math import isclose
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from src.catboost_models import CATBOOST_ITERATIONS, MODEL_TARGETS, catboost_settings
from src.catboost_models import fit_model as fit_catboost, load_model as load_catboost
from src.data import FEATURE_COLUMNS, TARGET_COLUMNS, fit_feature_medians, load_training_data, make_splits, transform_features
from src.evaluation import SOURCES, regression_metrics, select_sources
from src.final_report import write_final_report
from src.realmlp_models import fit_model as fit_realmlp, load_model as load_realmlp
from train_stage1 import OUTPUT_COLUMNS, ROOT, digest, write_json


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_protocol(data_dir, stage1):
    """Check the original inputs and the selection against the saved development predictions."""
    manifest = read_json(stage1 / "manifest.json")
    input_names = ("train_samples.csv", "train_features.csv")
    hashes = {name: digest(data_dir / name) for name in input_names}
    if manifest["mode"] != "stage1" or manifest["holdout_scored"] is not False:
        raise ValueError("Expected a completed development-only stage1 run")
    if hashes != manifest["data_sha256"]:
        raise ValueError("Data hashes differ from stage1")
    schema = manifest.get("schema_version", 1)
    if schema not in (1, 2):
        raise ValueError("Unsupported stage1 manifest version")
    settings = catboost_settings(CATBOOST_ITERATIONS)
    if schema == 1:
        del settings["task_type"]  # The original manifest omitted this field.
    settings["features"] = list(FEATURE_COLUMNS)
    if any(manifest.get(key) != value for key, value in settings.items()):
        raise ValueError("Stage1 training settings differ from the fixed CatBoost protocol")
    if schema == 2:
        for filename, key in (("oof.csv", "oof_sha256"), ("selection.json", "selection_sha256")):
            if digest(stage1 / filename) != manifest.get(key):
                raise ValueError(f"Stage1 {filename} hash differs from its manifest")
    split_file = stage1 / "split_manifest.csv"
    if digest(split_file) != manifest["split_sha256"]:
        raise ValueError("Split manifest hash differs from stage1")
    data = load_training_data(data_dir)
    splits = pd.read_csv(split_file, dtype={"sample_id": "string"})
    expected = make_splits(data, seed=manifest["seed"])
    pd.testing.assert_frame_equal(splits, expected)
    is_dev = splits["split"].eq("development")
    if (int(is_dev.sum()), int((~is_dev).sum())) != (manifest["development_n"], manifest["holdout_n"]):
        raise ValueError("Stage1 partition sizes differ from its recorded configuration")
    ref = data.loc[is_dev].set_index("sample_id")
    oof = (pd.read_csv(stage1 / "oof.csv", dtype={"sample_id": "string"}, float_precision="round_trip")
           .set_index("sample_id", verify_integrity=True))
    if not ref.index.equals(oof.index) or not np.array_equal(oof["fold"], splits.loc[is_dev, "fold"]):
        raise ValueError("Development OOF predictions and the saved fold assignment differ")
    errors = {}
    for raw_name, target in OUTPUT_COLUMNS.items():
        # Original target values may differ at the last bit after the first CSV parse.
        np.testing.assert_allclose(oof[target], ref[raw_name], atol=1e-12, rtol=0)
        errors[target] = {source: regression_metrics(oof[target], oof[f"{source}_{target}"])["wmape_pct"]
                          for source in SOURCES[target]}
    scores = pd.Series({(target, source): value for target, values in errors.items() for source, value in values.items()})
    expected_selection = select_sources(scores)
    selection = read_json(stage1 / "selection.json")
    sources_agree = all(selection.get(key) == expected_selection[key] for key in ("iron_source", "time_source"))
    if not sources_agree or not isclose(selection["mean_wmape_pct"], expected_selection["mean_wmape_pct"],
                                       abs_tol=1e-12, rel_tol=0):
        raise ValueError("Recorded selection differs from the recomputed development selection")
    return data, splits, manifest, selection


def predict_checked(fit, load, config, x_train, y_train, x_eval, folder, **params):
    fitted = fit(config, x_train, y_train, **params)
    fitted.save(folder)
    prediction = fitted.predict(x_eval)
    if not prediction.index.equals(x_eval.index):
        raise ValueError(f"Prediction IDs differ for {folder}")
    restored = load(folder).predict(x_eval)
    pd.testing.assert_frame_equal(prediction, restored, rtol=1e-7, atol=1e-8)
    values = restored.to_numpy()
    if not np.isfinite(values).all() or (values <= 0).any():
        raise ValueError(f"Expected finite positive predictions in original units for {folder}")
    return restored


def run(data_dir, stage1, work, smoke):
    def log(message):
        line = f"{datetime.now(timezone.utc).isoformat()} {message}"
        print(line, flush=True)
        with (work / "run.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    data, splits, prior, selection = load_protocol(data_dir, stage1)
    dev = splits["split"].eq("development")
    if smoke:
        is_eval = dev & splits["fold"].eq(0)
        train = data.loc[dev & ~is_eval]
        reference = data.loc[is_eval]
    else:
        train = data.loc[dev]
        reference = data.loc[~dev]
    medians = fit_feature_medians(train)
    write_json(work / "feature_medians.json", medians.to_dict())
    train_x = transform_features(train, medians)
    eval_x = transform_features(reference, medians)
    train_y = train[list(TARGET_COLUMNS)]
    iron_source, time_source = selection["iron_source"], selection["time_source"]
    selected = {"iron": iron_source, "time": time_source}
    realmlp_configs = list(dict.fromkeys(selected.values()))
    iterations = 2 if smoke else prior["iterations"]
    epochs = 2 if smoke else 256
    manifest = {
        "mode": "smoke_development_fold_0" if smoke else "stage2",
        "stage1_data_sha256": prior["data_sha256"],
        "stage1_split_sha256": prior["split_sha256"],
        "stage1_selection_sha256": digest(stage1 / "selection.json"),
        "stage1_oof_sha256": digest(stage1 / "oof.csv"),
        "code_sha256": {p.relative_to(ROOT).as_posix(): digest(p)
                        for p in [Path(__file__).resolve(), *sorted((ROOT / "src").glob("*.py"))]},
        "selection": selection, "train_n": len(train), "evaluation_n": len(reference),
        "catboost_iterations": iterations, "realmlp_max_epochs": epochs,
        "realmlp_configurations": realmlp_configs,
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("catboost", "numpy", "pandas", "pytabkit", "torch",
                                            "pytorch-lightning", "scikit-learn", "matplotlib")},
    }
    write_json(work / "manifest.json", manifest)
    log(f"mode={manifest['mode']} train={len(train)} evaluation={len(reference)} "
        f"frozen_iron={iron_source} frozen_time={time_source}")
    predictions = reference[["sample_id", "spout_no", *TARGET_COLUMNS]].rename(columns=OUTPUT_COLUMNS).copy()
    for config in MODEL_TARGETS:
        start = perf_counter()
        prediction = predict_checked(fit_catboost, load_catboost, config, train_x, train_y, eval_x,
                                     work / "catboost" / config, iterations=iterations)
        for source, target in OUTPUT_COLUMNS.items():
            if source in prediction:
                predictions[f"{config}_{target}"] = prediction[source]
        log(f"catboost={config} iterations={iterations} seconds={perf_counter()-start:.2f} reload=passed")
    for config in realmlp_configs:
        start = perf_counter()
        prediction = predict_checked(fit_realmlp, load_realmlp, config, train_x, train_y, eval_x,
                                     work / "realmlp" / config, epochs=epochs)
        for source, target in OUTPUT_COLUMNS.items():
            if config == selected[target]:
                predictions[f"realmlp_{target}"] = prediction[source]
        log(f"realmlp={config} epochs={epochs} seconds={perf_counter()-start:.2f} reload=passed")
    path = work / "predictions.csv"
    predictions.to_csv(path, index=False)
    saved = pd.read_csv(path, dtype={"sample_id": "string"}, float_precision="round_trip")
    pd.testing.assert_series_equal(saved["sample_id"], reference["sample_id"].reset_index(drop=True))
    write_final_report(saved, iron_source, time_source, work, smoke=smoke)
    manifest["predictions_sha256"] = digest(path)
    manifest["metrics_sha256"] = digest(work / "final_metrics.csv")
    write_json(work / "manifest.json", manifest)
    log(f"complete catboost_fits=4 realmlp_fits={len(realmlp_configs)} prediction_rows={len(saved)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--stage1-dir", type=Path, default=ROOT / "artifacts" / "stage1")
    parser.add_argument("--output-dir", type=Path, help="New directory for this run")
    parser.add_argument("--smoke", action="store_true", help="Test with two iterations on development fold 0")
    args = parser.parse_args()
    dest = args.output_dir or ROOT / "artifacts" / ("stage2_smoke" if args.smoke else "stage2")
    dest = dest.resolve()
    if dest.exists():
        parser.error(f"Output directory already exists: {dest}. Choose a new --output-dir.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".stage2-") as tmp:
        work = Path(tmp) / "results"
        work.mkdir()
        run(args.data_dir.resolve(), args.stage1_dir.resolve(), work, args.smoke)
        work.rename(dest)
    print(f"Output: {dest}", flush=True)


if __name__ == "__main__":
    main()

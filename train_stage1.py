"""Run the four CatBoost comparisons on the development folds."""

import argparse
from datetime import datetime, timezone
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd

from src.catboost_models import CATBOOST_ITERATIONS, MODEL_TARGETS, catboost_settings, fit_model, load_model
from src.data import (
    FEATURE_COLUMNS, TARGET_COLUMNS, fit_feature_medians, load_training_data, make_splits,
    transform_features,
)
from src.evaluation import evaluate_stage1


ROOT = Path(__file__).resolve().parent
TARGETS = list(TARGET_COLUMNS)
OUTPUT_COLUMNS = {"tap_iron": "iron", "tap_time_len": "time"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def fit_fold(train, valid, fold, iterations, work, log):
    fold_dir = work / f"fold_{fold}"
    fold_dir.mkdir()
    medians = fit_feature_medians(train)
    write_json(fold_dir / "feature_medians.json", medians.to_dict())
    x_train = transform_features(train, medians)
    x_valid = transform_features(valid, medians)
    y_train = train[TARGETS]
    result = valid[["sample_id", "spout_no", *TARGETS]].rename(columns=OUTPUT_COLUMNS).copy()
    result["fold"] = fold
    result["median_iron"] = y_train["tap_iron"].median()
    result["median_time"] = y_train["tap_time_len"].median()

    for config in MODEL_TARGETS:
        start = perf_counter()
        model = fit_model(config, x_train, y_train, iterations=iterations)
        path = fold_dir / config
        model.save(path)
        predictions = model.predict(x_valid)
        restored = load_model(path).predict(x_valid)
        if not predictions.index.equals(valid.index):
            raise ValueError("Prediction index differs from validation sample order")
        pd.testing.assert_frame_equal(restored, predictions, check_exact=False, rtol=1e-12, atol=1e-12)
        values = predictions.to_numpy()
        if not np.isfinite(values).all() or (values <= 0).any():
            raise ValueError(f"Invalid original-unit predictions in {config}, fold {fold}")
        for source, name in OUTPUT_COLUMNS.items():
            if source in predictions:
                result[f"{config}_{name}"] = predictions[source]
        log(f"fold={fold} config={config} train_n={len(train)} valid_n={len(valid)} "
            f"iterations={iterations} seconds={perf_counter()-start:.2f} reload=passed")
    return result


def run(data_dir, work, smoke):
    def log(message):
        line = f"{datetime.now(timezone.utc).isoformat()} {message}"
        print(line, flush=True)
        with (work / "run.log").open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")

    data = load_training_data(data_dir)
    splits = make_splits(data, seed=42)
    if not np.array_equal(splits["sample_id"], data["sample_id"]):
        raise ValueError("Split manifest differs from input sample order")
    splits.to_csv(work / "split_manifest.csv", index=False)
    dev_mask = splits["split"].eq("development")
    dev_plan = splits.loc[dev_mask].copy()
    dev = data.loc[dev_mask].copy()
    del data
    iterations = 2 if smoke else CATBOOST_ITERATIONS
    metadata = {
        "schema_version": 2,
        "mode": "smoke" if smoke else "stage1",
        "data_sha256": {n: digest(data_dir / n) for n in ("train_features.csv", "train_samples.csv")},
        "code_sha256": {name: digest(ROOT / name) for name in (
            "train_stage1.py", "src/__init__.py", "src/catboost_models.py", "src/data.py", "src/evaluation.py"
        )},
        "python": platform.python_version(),
        "packages": {k: version(k) for k in ("catboost", "numpy", "pandas", "scikit-learn", "matplotlib")},
        **catboost_settings(iterations),
        "features": list(FEATURE_COLUMNS),
        "split_sha256": digest(work / "split_manifest.csv"), "development_n": len(dev),
        "holdout_n": len(splits) - len(dev), "holdout_scored": False,
    }
    log(f"mode={metadata['mode']} development={len(dev)} holdout_reserved={len(splits)-len(dev)}")
    frames = []
    for fold in sorted(dev_plan["fold"].unique()):
        is_valid = dev_plan["fold"].eq(fold)
        frames.append(fit_fold(dev.loc[~is_valid], dev.loc[is_valid], int(fold), iterations, work, log))
    oof = pd.concat(frames).loc[dev.index]
    oof.to_csv(work / "oof.csv", index=False)
    # Score the persisted values so that the reported selection can be independently recomputed.
    saved = pd.read_csv(work / "oof.csv", dtype={"sample_id": str}, float_precision="round_trip")
    evaluate_stage1(saved, dev_plan.set_index("sample_id")["fold"], work)
    write_json(work / "manifest.json", {
        **metadata,
        "oof_sha256": digest(work / "oof.csv"),
        "selection_sha256": digest(work / "selection.json"),
    })
    log(f"complete fits=12 oof_rows={len(saved)} holdout_scored=false")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, help="New directory for this run")
    parser.add_argument("--smoke", action="store_true", help="Use two trees per fit to check the full path")
    args = parser.parse_args()
    dest = args.output_dir or ROOT / "artifacts" / ("stage1_smoke" if args.smoke else "stage1")
    dest = dest.resolve()
    if dest.exists():
        parser.error(f"Output directory already exists: {dest}. Choose a new --output-dir.")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=dest.parent, prefix=".stage1-") as tmp:
        work = Path(tmp) / "results"
        work.mkdir()
        run(args.data_dir.resolve(), work, args.smoke)
        work.rename(dest)
    print(f"Output: {dest}", flush=True)


if __name__ == "__main__":
    main()

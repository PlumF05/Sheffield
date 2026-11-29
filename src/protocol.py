"""Shared artifact checks and model reload verification."""

from hashlib import sha256
import json
from math import isclose
from pathlib import Path

import numpy as np
import pandas as pd

from .catboost_models import CATBOOST_ITERATIONS, catboost_settings
from .data import FEATURE_COLUMNS, load_training_data, make_splits
from .evaluation import SOURCES, regression_metrics, select_sources


ROOT = Path(__file__).resolve().parents[1]
OUTPUT_COLUMNS = {"tap_iron": "iron", "tap_time_len": "time"}


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def write_json(path, payload):
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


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

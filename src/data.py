"""Read the official labeled samples and prepare fold-local model inputs."""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, train_test_split


FEATURE_COLUMNS = (
    "air_volume", "cold_air_press", "hot_air_press", "oxygen", "hot_air_temp",
    "coal_rate", "humidity", "gas_rate", "furnace_top_press", "upper_press_diff",
    "lower_press_diff", "total_press_diff", "air_press_ratio", "furnace_top_temp_avg",
    "air_speed", "furnace_throat_temp", "pig", "all_quality", "consumption",
    "fuel_rate", "coke_rate",
)
TARGET_COLUMNS = ("tap_iron", "tap_time_len")


def _read_id_table(path: Path, expected_columns: tuple[str, ...]) -> pd.DataFrame:
    frame = pd.read_csv(path, encoding="utf-8-sig", dtype={"sample_id": "string"})
    missing = set(expected_columns) - set(frame.columns)
    extra = set(frame.columns) - set(expected_columns)
    if missing or extra:
        raise ValueError(f"{path.name}: missing columns {sorted(missing)}, extra columns {sorted(extra)}")
    ids = frame["sample_id"]
    if frame.empty or ids.isna().any() or ids.str.strip().eq("").any():
        raise ValueError(f"{path.name}: expected non-empty sample IDs")
    if ids.str.strip().ne(ids).any() or ids.duplicated().any():
        raise ValueError(f"{path.name}: sample IDs must be unique and have no surrounding whitespace")
    return frame


def load_training_data(data_dir: str | Path) -> pd.DataFrame:
    """Join by ID in train_samples.csv order; retain spout_no for splitting only."""
    base = Path(data_dir)
    samples = _read_id_table(base / "train_samples.csv", ("sample_id", "spout_no", *TARGET_COLUMNS))
    features = _read_id_table(base / "train_features.csv", ("sample_id", *FEATURE_COLUMNS))
    if set(samples["sample_id"]) != set(features["sample_id"]):
        raise ValueError("train_samples.csv and train_features.csv contain different sample IDs")
    data = samples.merge(features, on="sample_id", how="left", validate="one_to_one", sort=False)
    if data["spout_no"].isna().any() or data["spout_no"].astype(str).str.strip().eq("").any():
        raise ValueError("spout_no is required for stratification")
    for name in (*FEATURE_COLUMNS, *TARGET_COLUMNS):
        data[name] = pd.to_numeric(data[name], errors="raise")
    targets = data.loc[:, list(TARGET_COLUMNS)].to_numpy(dtype=float)
    if not np.isfinite(targets).all() or (targets <= 0).any():
        raise ValueError("Iron and time labels must be finite and strictly positive")
    if np.isinf(data.loc[:, list(FEATURE_COLUMNS)].to_numpy(dtype=float)).any():
        raise ValueError("Process inputs contain infinite values")
    return data.loc[:, ["sample_id", "spout_no", *FEATURE_COLUMNS, *TARGET_COLUMNS]]


def make_splits(data: pd.DataFrame, seed: int = 42) -> pd.DataFrame:
    """Reserve 20% by spout and assign one of three OOF folds to each development ID."""
    positions = np.arange(len(data))
    spouts = data["spout_no"].to_numpy()
    dev, _ = train_test_split(positions, test_size=0.2, stratify=spouts, random_state=seed)
    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed)
    folds = np.full(len(data), -1, dtype=int)
    for fold, (_, valid) in enumerate(cv.split(dev, spouts[dev])):
        folds[dev[valid]] = fold
    result = data.loc[:, ["sample_id", "spout_no"]].copy()
    result["split"] = np.where(folds == -1, "holdout", "development")
    result["fold"] = folds
    return result


def fit_feature_medians(train_rows: pd.DataFrame) -> pd.Series:
    """Fit the imputation values on this training partition."""
    medians = train_rows.loc[:, list(FEATURE_COLUMNS)].median()
    if not np.isfinite(medians.to_numpy(dtype=float)).all():
        raise ValueError("Each process input needs finite observations in the training fold")
    return medians


def transform_features(rows: pd.DataFrame, medians: pd.Series) -> pd.DataFrame:
    """Apply the training medians and emit the same 21 numeric inputs in stable order."""
    if set(medians.index) != set(FEATURE_COLUMNS) or medians.index.has_duplicates:
        raise ValueError("Imputation medians must contain exactly the expected process inputs")
    result = rows.loc[:, list(FEATURE_COLUMNS)].fillna(medians)
    if not np.isfinite(result.to_numpy(dtype=float)).all():
        raise ValueError("Non-finite model input after imputation")
    return result

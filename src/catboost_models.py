"""CatBoost baselines and fold-local target transforms for the tapping study."""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor


MODEL_TARGETS = {
    "A": ("tap_iron",),
    "B": ("tap_time_len",),
    "C": ("tap_iron", "tap_time_len"),
    "D": ("tap_iron", "tap_time_len", "tap_rate"),
}
CATBOOST_ITERATIONS = 500
RATE_SQUARED_ERROR_WEIGHT = 0.5
CATBOOST_PARAMETERS = {
    "depth": 6,
    "learning_rate": 0.05,
    "bootstrap_type": "Bernoulli",
    "subsample": 0.8,
    "random_seed": 42,
    "thread_count": 16,
    "task_type": "CPU",
}


def catboost_settings(iterations: int) -> dict:
    """Describe the fixed settings in the same form as the original manifest."""
    settings = dict(CATBOOST_PARAMETERS)
    settings["seed"] = settings.pop("random_seed")
    return {**settings, "iterations": iterations, "rate_squared_error_weight": RATE_SQUARED_ERROR_WEIGHT}


def _training_outputs(y: pd.DataFrame, names: tuple[str, ...]) -> np.ndarray:
    """Compute physical rate before transforming time to log space."""
    columns = []
    for name in names:
        if name == "tap_rate":
            values = y["tap_iron"].to_numpy(dtype=float) / y["tap_time_len"].to_numpy(dtype=float)
        elif name == "tap_time_len":
            values = np.log(y[name].to_numpy(dtype=float))
        else:
            values = y[name].to_numpy(dtype=float)
        columns.append(values)
    outputs = np.column_stack(columns)
    if not np.isfinite(outputs).all():
        raise ValueError("Training targets must be finite in transformed space")
    return outputs


@dataclass
class TargetTransform:
    """Per-output mean and population standard deviation fitted on training rows."""

    names: tuple[str, ...]
    mean: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    @classmethod
    def fit(cls, config: str, y: pd.DataFrame):
        names = MODEL_TARGETS[config]
        required = [name for name in names if name != "tap_rate"]
        raw = y.loc[:, required].to_numpy(dtype=float)
        if not np.isfinite(raw).all() or np.any(raw <= 0):
            raise ValueError("Training targets must contain finite positive values")
        outputs = _training_outputs(y, names)
        scale = outputs.std(axis=0)
        scale[scale == 0] = 1.0
        # MultiRMSE squares residuals; sqrt(0.5) makes the rate weight 0.5.
        weights = np.array([math.sqrt(RATE_SQUARED_ERROR_WEIGHT) if name == "tap_rate" else 1.0
                            for name in names])
        return cls(names, outputs.mean(axis=0), scale, weights)

    def transform(self, y: pd.DataFrame) -> np.ndarray:
        return (_training_outputs(y, self.names) - self.mean) / self.scale * self.weights

    def inverse(self, prediction: np.ndarray, index: pd.Index) -> pd.DataFrame:
        array = np.asarray(prediction, dtype=float)
        if len(self.names) == 1 and array.ndim == 1:
            array = array[:, None]
        if array.shape != (len(index), len(self.names)):
            raise ValueError(f"Unexpected prediction shape: {array.shape}")
        raw = array / self.weights * self.scale + self.mean
        if "tap_time_len" in self.names:
            j = self.names.index("tap_time_len")
            raw[:, j] = np.exp(raw[:, j])
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite prediction after restoring original units")
        return pd.DataFrame(raw, columns=self.names, index=index)


@dataclass
class FittedCatBoost:
    config: str
    model: CatBoostRegressor
    target_transform: TargetTransform

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        if list(X.columns) != self.model.feature_names_:
            raise ValueError("Prediction feature names/order do not match the trained model")
        prediction = self.model.predict(X, thread_count=CATBOOST_PARAMETERS["thread_count"])
        return self.target_transform.inverse(prediction, X.index)

    def save(self, directory: Path) -> None:
        """Store the native CBM and human-readable target metadata together."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "model.cbm"
        self.model.save_model(str(path))
        transform = self.target_transform
        metadata = {
            "config": self.config,
            "feature_names": self.model.feature_names_,
            "parameters": self.model.get_params(),
            "effective_parameters": self.model.get_all_params(),
            "target_names": list(transform.names),
            "mean": transform.mean.tolist(),
            "scale": transform.scale.tolist(),
            "output_multipliers": transform.weights.tolist(),
            "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
        (directory / "targets.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def fit_model(
    config: str,
    X_train: pd.DataFrame,
    y_train: pd.DataFrame,
    *,
    iterations: int = CATBOOST_ITERATIONS,
    depth: int = CATBOOST_PARAMETERS["depth"],
    learning_rate: float = CATBOOST_PARAMETERS["learning_rate"],
    l2_leaf_reg: float = 3.0,
) -> FittedCatBoost:
    """Fit one configuration on one training fold; the caller supplies processed inputs."""
    if config not in MODEL_TARGETS:
        raise ValueError(f"Unknown configuration: {config}")
    if not X_train.index.equals(y_train.index) or len(X_train) == 0:
        raise ValueError("Training features and targets must be nonempty and index-aligned")
    transform = TargetTransform.fit(config, y_train)
    labels = transform.transform(y_train)
    multi = labels.shape[1] > 1
    parameters = {**CATBOOST_PARAMETERS, "depth": depth, "learning_rate": learning_rate}
    model = CatBoostRegressor(
        loss_function="MultiRMSE" if multi else "RMSE",
        iterations=iterations,
        l2_leaf_reg=l2_leaf_reg,
        **parameters,
        allow_writing_files=False,
        verbose=False,
    )
    model.fit(X_train, labels if multi else labels[:, 0])
    return FittedCatBoost(config, model, transform)


def load_model(directory: Path) -> FittedCatBoost:
    directory = Path(directory)
    meta = json.loads((directory / "targets.json").read_text(encoding="utf-8"))
    path = directory / "model.cbm"
    if hashlib.sha256(path.read_bytes()).hexdigest() != meta["model_sha256"]:
        raise ValueError("Model hash does not match target metadata")
    names = MODEL_TARGETS[meta["config"]]
    if list(names) != meta["target_names"]:
        raise ValueError("Stored target names do not match configuration")
    transform = TargetTransform(
        names, np.asarray(meta["mean"]), np.asarray(meta["scale"]), np.asarray(meta["output_multipliers"])
    )
    settings = CatBoostRegressor().load_model(str(path))
    if settings.feature_names_ != meta["feature_names"]:
        raise ValueError("Stored model and feature names disagree")
    return FittedCatBoost(meta["config"], settings, transform)

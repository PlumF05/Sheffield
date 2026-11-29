"""Refit the selected target configuration with the RealMLP backbone."""

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import pandas as pd
from pytabkit import RealMLP_TD_Regressor
import torch

from .catboost_models import MODEL_TARGETS, TargetTransform


@dataclass
class FittedRealMLP:
    config: str
    model: RealMLP_TD_Regressor
    target_transform: TargetTransform
    feature_names: tuple[str, ...]

    def predict(self, X: pd.DataFrame) -> pd.DataFrame:
        if tuple(X.columns) != self.feature_names:
            raise ValueError("Prediction feature names/order do not match the trained model")
        return self.target_transform.inverse(self.model.predict(X), X.index)

    def save(self, directory: Path) -> None:
        """Store the fitted estimator and the original-unit target transform."""
        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / "model.pt"
        torch.save({"model": self.model, "feature_names": self.feature_names}, path)
        transform = self.target_transform
        metadata = {
            "config": self.config,
            "feature_names": list(self.feature_names),
            "parameters": self.model.get_params(),
            "effective_parameters": self.model.get_config(),
            "target_names": list(transform.names),
            "mean": transform.mean.tolist(),
            "scale": transform.scale.tolist(),
            "output_multipliers": transform.weights.tolist(),
            "model_sha256": sha256(path.read_bytes()).hexdigest(),
        }
        (directory / "targets.json").write_text(
            json.dumps(metadata, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )


def fit_model(
    config: str, X_train: pd.DataFrame, y_train: pd.DataFrame, *,
    epochs: int = 256, device: str = "cuda",
) -> FittedRealMLP:
    """Fit one model over all supplied development rows at a fixed epoch count."""
    if config not in MODEL_TARGETS:
        raise ValueError(f"Unknown configuration: {config}")
    if not X_train.index.equals(y_train.index) or X_train.empty:
        raise ValueError("Training features and targets must be nonempty and index-aligned")
    if epochs < 1:
        raise ValueError("Training epochs must be positive")
    transform = TargetTransform.fit(config, y_train)
    labels = transform.transform(y_train)
    model = RealMLP_TD_Regressor(
        device=device,
        random_state=42,
        n_cv=1,
        n_refit=0,
        n_repeats=1,
        val_fraction=0.0,
        n_threads=4,
        n_epochs=epochs,
        hidden_sizes=[512],
        num_emb_type="pbld",
        train_metric_name="mse",
        normalize_output=False,
        use_early_stopping=False,
        verbosity=0,
    )
    model.fit(X_train, labels[:, 0] if labels.shape[1] == 1 else labels)
    return FittedRealMLP(config, model, transform, tuple(X_train.columns))


def load_model(directory: Path, *, device: str | None = None) -> FittedRealMLP:
    """Load a model from a trusted course run and select its prediction device."""
    directory = Path(directory)
    meta = json.loads((directory / "targets.json").read_text(encoding="utf-8"))
    path = directory / "model.pt"
    if sha256(path.read_bytes()).hexdigest() != meta["model_sha256"]:
        raise ValueError("Model hash does not match target metadata")
    names = MODEL_TARGETS[meta["config"]]
    if list(names) != meta["target_names"]:
        raise ValueError("Stored target names do not match configuration")
    feature_names = tuple(meta["feature_names"])
    if device is None:
        device = meta["parameters"]["device"]
    saved = torch.load(path, map_location=device, weights_only=False)
    model = saved["model"]
    if not isinstance(model, RealMLP_TD_Regressor):
        raise ValueError("Stored estimator is not a RealMLP regressor")
    if saved["feature_names"] != feature_names:
        raise ValueError("Stored model and feature names disagree")
    model.to(device)
    transform = TargetTransform(
        names, np.asarray(meta["mean"]), np.asarray(meta["scale"]), np.asarray(meta["output_multipliers"])
    )
    return FittedRealMLP(meta["config"], model, transform, feature_names)

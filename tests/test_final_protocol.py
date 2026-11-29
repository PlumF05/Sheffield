"""Protect the link between the frozen development selection and the final run."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from evaluate_final import load_protocol
from src.catboost_models import CATBOOST_ITERATIONS, catboost_settings
from src.data import FEATURE_COLUMNS, load_training_data, make_splits
from src.evaluation import regression_metrics
from train_stage1 import digest, write_json


class FinalProtocolTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name) / "data"
        self.stage1 = Path(tmp.name) / "stage1"
        self.data.mkdir()
        self.stage1.mkdir()
        n = 40
        samples = pd.DataFrame({
            "sample_id": [f"row-{i:02}" for i in range(n)],
            "spout_no": [1, 2] * (n // 2),
            "tap_iron": np.arange(n) + 100.0,
            "tap_time_len": np.arange(n) + 60.0,
        })
        features = pd.DataFrame({name: np.arange(n) for name in FEATURE_COLUMNS})
        features.insert(0, "sample_id", samples["sample_id"])
        samples.to_csv(self.data / "train_samples.csv", index=False)
        features.to_csv(self.data / "train_features.csv", index=False)
        splits = make_splits(load_training_data(self.data))
        splits.to_csv(self.stage1 / "split_manifest.csv", index=False)
        dev = splits["split"].eq("development")
        oof = samples.loc[dev, ["sample_id", "tap_iron", "tap_time_len"]].rename(
            columns={"tap_iron": "iron", "tap_time_len": "time"})
        oof["fold"] = splits.loc[dev, "fold"]
        for name, source, error in [
            ("iron", "A", 2), ("iron", "C", 3), ("iron", "D", 1),
            ("time", "B", 1), ("time", "C", 2), ("time", "D", 3),
        ]:
            oof[f"{source}_{name}"] = oof[name] + error
        self.oof = oof
        oof.to_csv(self.stage1 / "oof.csv", index=False)
        mean = (regression_metrics(oof["iron"], oof["D_iron"])["wmape_pct"]
                + regression_metrics(oof["time"], oof["B_time"])["wmape_pct"]) / 2
        self.selection = {"iron_source": "D", "time_source": "B", "mean_wmape_pct": mean}
        write_json(self.stage1 / "selection.json", self.selection)
        self.manifest = {
            **catboost_settings(CATBOOST_ITERATIONS),
            "features": list(FEATURE_COLUMNS),
            "mode": "stage1",
            "holdout_scored": False,
            "development_n": 32,
            "holdout_n": 8,
            "data_sha256": {p.name: digest(p) for p in self.data.glob("*.csv")},
            "split_sha256": digest(self.stage1 / "split_manifest.csv"),
        }
        write_json(self.stage1 / "manifest.json", self.manifest)

    def test_loads_frozen_sources(self):
        _, splits, _, selection = load_protocol(self.data, self.stage1)
        self.assertEqual(selection, self.selection)
        self.assertEqual(int(splits["split"].eq("holdout").sum()), 8)

    def test_rejects_changed_selection(self):
        write_json(self.stage1 / "selection.json", {**self.selection, "iron_source": "C"})
        with self.assertRaisesRegex(ValueError, "recomputed development selection"):
            load_protocol(self.data, self.stage1)

    def test_rejects_changed_folds_and_data(self):
        self.oof.iloc[0, self.oof.columns.get_loc("fold")] = -1
        self.oof.to_csv(self.stage1 / "oof.csv", index=False)
        with self.assertRaisesRegex(ValueError, "fold assignment"):
            load_protocol(self.data, self.stage1)
        samples = self.data / "train_samples.csv"
        samples.write_bytes(samples.read_bytes() + b"\n")
        with self.assertRaisesRegex(ValueError, "Data hashes differ"):
            load_protocol(self.data, self.stage1)

    def test_rejects_changed_training_settings(self):
        write_json(self.stage1 / "manifest.json", {**self.manifest, "depth": 4})
        with self.assertRaisesRegex(ValueError, "training settings"):
            load_protocol(self.data, self.stage1)

    def test_versioned_manifest_rejects_changed_oof_even_if_winner_is_unchanged(self):
        oof_path = self.stage1 / "oof.csv"
        write_json(self.stage1 / "manifest.json", {
            **self.manifest, "schema_version": 2, "oof_sha256": digest(oof_path),
            "selection_sha256": digest(self.stage1 / "selection.json"),
        })
        load_protocol(self.data, self.stage1)
        self.oof["A_iron"] += 1
        self.oof.to_csv(oof_path, index=False)
        with self.assertRaisesRegex(ValueError, "oof.csv hash"):
            load_protocol(self.data, self.stage1)

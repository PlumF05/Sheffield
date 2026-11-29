import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.data import (
    FEATURE_COLUMNS, fit_feature_medians, load_training_data, make_splits,
    transform_features,
)


class CourseDataTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.base = Path(self.temp.name)
        n = 150
        self.ids = [f"{i:04d}" for i in range(n)]
        self.features = pd.DataFrame({c: np.arange(n, dtype=float) for c in FEATURE_COLUMNS})
        self.features.insert(0, "sample_id", self.ids)
        self.samples = pd.DataFrame({
            "sample_id": self.ids, "spout_no": [1, 2] * (n // 2),
            "tap_iron": np.arange(n) + 200, "tap_time_len": np.arange(n) + 80,
        })
        self.features.iloc[::-1].to_csv(self.base / "train_features.csv", index=False)
        self.samples.to_csv(self.base / "train_samples.csv", index=False)

    def test_join_by_id_and_numeric_features(self):
        data = load_training_data(self.base)
        self.assertEqual(data.sample_id.tolist(), self.ids)
        np.testing.assert_array_equal(data["oxygen"], np.arange(len(self.ids)))
        self.assertEqual(len(FEATURE_COLUMNS), 21)

    def test_refuse_unmatched_duplicate_or_blank_ids(self):
        for bad_id in ("unknown", self.ids[1], ""):
            with self.subTest(bad_id=bad_id):
                bad = self.features.copy()
                bad.loc[0, "sample_id"] = bad_id
                bad.to_csv(self.base / "train_features.csv", index=False)
                with self.assertRaises(ValueError):
                    load_training_data(self.base)

    def test_refuse_invalid_rate_label(self):
        for value in (0.0, -1.0, np.nan, np.inf):
            with self.subTest(value=value):
                bad = self.samples.copy()
                bad["tap_time_len"] = bad["tap_time_len"].astype(float)
                bad.loc[0, "tap_time_len"] = value
                bad.to_csv(self.base / "train_samples.csv", index=False)
                with self.assertRaisesRegex(ValueError, "strictly positive"):
                    load_training_data(self.base)

    def test_split_membership_and_stratification(self):
        d = load_training_data(self.base)
        s = make_splits(d)
        pd.testing.assert_frame_equal(s, make_splits(d.iloc[:, ::-1]))
        self.assertEqual(s.sample_id.tolist(), self.ids)
        self.assertEqual(s.fold.value_counts().to_dict(), {-1: 30, 0: 40, 1: 40, 2: 40})
        np.testing.assert_array_equal(s["split"].eq("holdout"), s.fold.eq(-1))
        for _, group in s.groupby("fold"):
            self.assertEqual(group.spout_no.value_counts()[1], group.spout_no.value_counts()[2])

    def test_imputation_uses_only_train_data_and_order(self):
        d = load_training_data(self.base)
        train = d.iloc[:3].copy()
        train.loc[1, "air_volume"] = np.nan
        valid = d.iloc[3:].copy()
        valid.loc[3, "air_volume"] = np.nan
        medians = fit_feature_medians(train)
        X = transform_features(valid.iloc[:, ::-1], medians)
        self.assertEqual(tuple(X.columns), FEATURE_COLUMNS)
        self.assertEqual(X.loc[3, "air_volume"], 1.0)
        self.assertEqual(X.loc[4, "air_volume"], 4.0)
        train["air_volume"] = np.nan
        with self.assertRaises(ValueError):
            fit_feature_medians(train)


if __name__ == "__main__":
    unittest.main()

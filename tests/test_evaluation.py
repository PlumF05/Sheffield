import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import pandas as pd

from src.evaluation import evaluate_stage1, regression_metrics


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)
        self.oof = pd.DataFrame({
            "sample_id": ["a", "b", "c", "d"], "fold": [0, 0, 1, 2],
            "iron": [8, 12, 20, 60], "time": [10, 5, 20, 5],
            "A_iron": [12, 16, 24, 64], "B_time": [10, 5, 20, 5],
            "C_iron": [10, 14, 22, 62], "C_time": [11, 6, 21, 6],
            "D_iron": [9, 13, 21, 61], "D_time": [12, 7, 22, 7],
        })
        self.expected = self.oof.set_index("sample_id")["fold"]

    def test_metrics_are_original_unit_mae_and_pooled_percentage(self):
        self.assertEqual(regression_metrics([2, 8], [3, 7]), {"mae": 1.0, "wmape_pct": 20.0})
        for true, pred in [([0], [1]), ([5], [-1]), ([2], [np.nan]), ([2], [3, 4])]:
            with self.subTest(true=true, pred=pred), self.assertRaises(ValueError):
                regression_metrics(true, pred)

    def test_pooled_selection_and_report(self):
        frozen = evaluate_stage1(self.oof.iloc[::-1], self.expected, self.out)
        self.assertEqual(frozen, {"iron_source": "D", "time_source": "B", "mean_wmape_pct": 2.0})
        self.assertEqual(json.loads((self.out / "selection.json").read_text()), frozen)
        scores = pd.read_csv(self.out / "candidate_metrics.csv")
        np.testing.assert_allclose(scores["mean_wmape_pct"], [8, 9, 12, 2])
        deltas = pd.read_csv(self.out / "fold_deltas.csv")
        mask = (deltas["target"] == "iron") & (deltas["comparison"] == "auxiliary")
        self.assertEqual(deltas.loc[mask & (deltas["fold"] == "all"), "delta_pp"].item(), -4.)
        self.assertTrue((self.out / "fold_deltas.png").is_file())
        self.assertTrue((self.out / "candidate_comparison.png").is_file())
        self.assertIn("3/3 折改善", (self.out / "stage1_report.md").read_text(encoding="utf-8"))

    def test_exact_tie_prefers_a_single_model(self):
        self.oof["C_iron"] = self.oof["D_iron"]
        self.oof["C_time"] = self.oof["B_time"]
        frozen = evaluate_stage1(self.oof, self.expected, self.out)
        self.assertEqual((frozen["iron_source"], frozen["time_source"]), ("C", "C"))

    def test_similar_displayed_scores_are_not_ties(self):
        # D is slightly worse than A for iron; the printed percentages round alike.
        self.oof["D_iron"] = self.oof["A_iron"].astype(float) + 1e-10
        self.oof["C_iron"] = self.oof["A_iron"] + 1
        self.oof["D_time"] = self.oof["time"]
        self.oof["B_time"] = self.oof["time"] + 1
        selected = evaluate_stage1(self.oof, self.expected, self.out)
        self.assertEqual((selected["iron_source"], selected["time_source"]), ("A", "D"))

    def test_bad_coverage_or_wrong_fold_is_rejected(self):
        for bad in [self.oof.iloc[:-1], self.oof.assign(sample_id=["a", "b", "c", "a"]),
                    self.oof.assign(sample_id=["a", "b", "c", "heldout_id"]),
                    self.oof.assign(fold=[1, 0, 0, 2])]:
            with self.subTest(rows=bad.index.tolist()), self.assertRaises(ValueError):
                evaluate_stage1(bad, self.expected, self.out)
        self.assertEqual(list(self.out.iterdir()), [])


if __name__ == "__main__":
    unittest.main()

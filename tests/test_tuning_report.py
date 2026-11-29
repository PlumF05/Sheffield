from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

import pandas as pd

from src.tuning_report import write_report


class TuningReportTests(TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({
            "sample_id": list("abcd"),
            "spout_no": [1, 1, 2, 2],
            "iron": [100.0] * 4,
            "iron_A0": [110.0] * 4,
            "iron_A_star": [104.0] * 4,
            "iron_D0": [108.0] * 4,
            "iron_D_star": [102.0] * 4,
            "iron_D_at_A_star": [103.0] * 4,
            "time": [50.0] * 4,
            "time_B8": [51.0] * 4,
        })

        def score(error):
            return {"wmape_pct": error, "mae": error,
                    "folds": [{"fold": index, "wmape_pct": error, "mae": error} for index in range(3)]}

        comparison = {
            "A0": score(10.0), "A_star": score(4.0), "D0": score(8.0), "D_star": score(2.0),
        }
        params = {"depth": 6, "learning_rate": 0.05, "iterations": 500, "l2_leaf_reg": 3}
        self.results = {
            "smoke": False, "selected": {
                group: {"params": params, "wmape_pct": comparison[group + "_star"]["wmape_pct"]}
                for group in ("A", "D")},
            "development": {"42": comparison, "99": comparison}, "stable": {"A": True, "D": True},
        }

    def test_frozen_timing_and_same_parameter_comparison(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            metrics = write_report(out, self.results, self.frame)
            self.assertEqual(metrics["A_star"]["iron_wmape_pct"], 4.0)
            self.assertEqual(metrics["D_star"]["mean_wmape_pct"], 2.0)
            contrasts = pd.read_csv(out / "contrasts.csv").set_index(["before", "after"])
            same = contrasts.loc[("A_star", "D_at_A_star")]
            self.assertEqual(tuple(same[["delta_wmape_pp", "lower_95_pp", "upper_95_pp"]]), (-1.0,) * 3)
            self.assertEqual(same["improved_n"], 4)
            self.assertIn("3/3", (out / "tuning_report.md").read_text(encoding="utf-8"))
            self.assertGreater((out / "tuning_comparison.png").stat().st_size, 1000)

    def test_smoke_has_no_intervals_and_rejects_duplicate_ids(self):
        with TemporaryDirectory() as temp:
            out = Path(temp)
            write_report(out, {**self.results, "smoke": True}, self.frame.drop(columns=["time_B8"]))
            self.assertIn("开发折短流程检查", (out / "tuning_report.md").read_text(encoding="utf-8"))
            self.assertNotIn("lower_95_pp", pd.read_csv(out / "contrasts.csv"))
            invalid = self.frame.assign(sample_id=["a", "b", "c", "c"])
            with self.assertRaisesRegex(ValueError, "unique"):
                write_report(out, self.results, invalid)

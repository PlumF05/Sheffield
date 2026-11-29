import tempfile
import unittest
from pathlib import Path

import pandas as pd

from src.final_report import write_final_report


class FinalReportTests(unittest.TestCase):
    def setUp(self):
        self.data = pd.DataFrame({
            "sample_id": ["test-1", "test-2", "test-3", "test-4"],
            "spout_no": [1, 1, 2, 2],
            "iron": [100, 300, 100, 300],
            "time": [10, 10, 20, 20],
            "A_iron": [120, 280, 120, 280],
            "B_time": [11, 10, 17, 20],
            "C_iron": [105, 305, 95, 305],
            "C_time": [11, 11, 21, 21],
            "D_iron": [100, 297, 100, 303],
            "D_time": [12, 12, 22, 22],
            "realmlp_iron": [101, 298, 101, 298],
            "realmlp_time": [10, 10, 20, 20],
        })

    def test_frozen_sources_and_paired_scoring(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            results = write_final_report(self.data, "D", "B", path)
            self.assertAlmostEqual(results["independent"]["iron_wmape_pct"], 10.0)
            self.assertAlmostEqual(results["joint"]["iron_wmape_pct"], 2.5)
            self.assertAlmostEqual(results["selected"]["iron_wmape_pct"], 0.75)
            self.assertAlmostEqual(results["selected"]["time_wmape_pct"], 100 * 4 / 60)
            self.assertAlmostEqual(results["selected"]["mean_wmape_pct"], (0.75 + 100 * 4 / 60) / 2)
            self.assertAlmostEqual(results["realmlp"]["iron_mae"], 1.5)

            changes = pd.read_csv(path / "final_paired_metrics.csv").set_index(["comparison", "target"])
            row = changes.loc[("realmlp_vs_selected", "iron")]
            self.assertAlmostEqual(row["delta_wmape_pp"], 0)
            self.assertEqual(tuple(row[["improved_n", "worse_n", "equal_n"]]), (2, 2, 0))
            spouts = pd.read_csv(path / "final_by_spout.csv").set_index(["spout_no", "candidate"])
            self.assertAlmostEqual(spouts.loc[(1, "selected"), "time_wmape_pct"], 5)
            self.assertAlmostEqual(spouts.loc[(2, "selected"), "time_wmape_pct"], 7.5)
            self.assertGreater((path / "final_comparison.png").stat().st_size, 1000)
            self.assertIn("最终留出集结果", (path / "final_report.md").read_text(encoding="utf-8"))

    def test_bootstrap_preserves_pairing_and_is_reproducible(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            for run in ("first", "repeat"):
                write_final_report(self.data, "D", "B", path / run)
            first = path / "first" / "final_uncertainty.csv"
            self.assertEqual(first.read_bytes(), (path / "repeat" / first.name).read_bytes())
            data = pd.read_csv(first).set_index(["comparison", "target"])
            self.assertEqual(len(data), 6)
            self.assertTrue(data["draws"].eq(20_000).all())
            self.assertTrue(data["seed"].eq(42).all())
            selected = data.loc["selected_vs_independent"]
            columns = ["delta_wmape_pp", "lower_95_pp", "upper_95_pp"]
            self.assertTrue(selected.loc["time", columns].eq(0).all())
            self.assertAlmostEqual(selected.loc["iron", "delta_wmape_pp"], -9.25)
            pd.testing.assert_series_equal(
                selected.loc["mean", columns], selected.loc["iron", columns] / 2, check_names=False
            )
            report = (path / "first" / "final_report.md").read_text(encoding="utf-8")
            self.assertIn("留出误差差值的波动", report)
            self.assertIn(first.name, report)

    def test_bootstrap_keeps_each_spout_sample_count(self):
        data = self.data.assign(iron=100, A_iron=110, D_iron=[95, 95, 80, 80])
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary)
            write_final_report(data, "D", "B", path)
            interval = pd.read_csv(path / "final_uncertainty.csv").set_index(["comparison", "target"])
            iron = interval.loc[("selected_vs_independent", "iron")]
            self.assertEqual(tuple(iron[["delta_wmape_pp", "lower_95_pp", "upper_95_pp"]]), (2.5, 2.5, 2.5))

    def test_rejects_invalid_evaluation_data(self):
        with tempfile.TemporaryDirectory() as temporary:
            with self.assertRaisesRegex(ValueError, "Frozen source"):
                write_final_report(self.data, "B", "A", temporary)
            with self.assertRaisesRegex(ValueError, "evaluation columns"):
                write_final_report(self.data.drop(columns="B_time"), "D", "B", temporary)
            duplicate = pd.concat([self.data, self.data.iloc[:1]])
            with self.assertRaisesRegex(ValueError, "sample IDs"):
                write_final_report(duplicate, "D", "B", temporary)
            invalid = self.data.assign(realmlp_iron=0)
            with self.assertRaisesRegex(ValueError, "positive"):
                write_final_report(invalid, "D", "B", temporary)

    def test_smoke_report_identifies_development_split(self):
        with tempfile.TemporaryDirectory() as temporary:
            write_final_report(self.data, "C", "C", temporary, smoke=True)
            report = (Path(temporary) / "final_report.md").read_text(encoding="utf-8")
            self.assertIn("开发集第 0 折短流程检查", report)
            self.assertNotIn("最终留出集结果", report)
            self.assertFalse((Path(temporary) / "final_uncertainty.csv").exists())


if __name__ == "__main__":
    unittest.main()

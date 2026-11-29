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


if __name__ == "__main__":
    unittest.main()

from unittest import TestCase

import numpy as np
import pandas as pd

from summarize_catboost_course import summarize


class CourseSummaryTests(TestCase):
    def setUp(self):
        labels = pd.DataFrame({"spout_no": [1, 2], "iron": [100.0, 100.0], "time": [20.0, 20.0]},
                              index=["row1", "row2"])
        self.stage = labels.assign(A_iron=[110, 90], C_iron=[108, 92], D_iron=[104, 96], B_time=[22, 18])
        self.pruning = labels.assign(iron_full=self.stage.D_iron, iron_pruned=self.stage.D_iron,
                                     time_full=self.stage.B_time, time_pruned=[21, 19])
        self.tuning = labels.assign(iron_A0=self.stage.A_iron, iron_C0=self.stage.C_iron,
                                    iron_D0=self.stage.D_iron, iron_D_star=[102, 98],
                                    time_B8=self.pruning.time_pruned)

    def test_alignment_and_incremental_contributions(self):
        result = summarize(self.pruning.iloc[::-1], self.tuning)
        np.testing.assert_allclose(result["mean_wmape_pct"], [10, 9, 7, 4.5, 3.5])
        np.testing.assert_allclose(result["delta_vs_previous_pp"].iloc[1:], [-1, -2, -2.5, -1])

    def test_rejects_a_different_partition_or_fixed_prediction(self):
        with self.assertRaisesRegex(ValueError, "holdout IDs"):
            summarize(self.pruning.iloc[:1], self.tuning)
        with self.assertRaises(AssertionError):
            summarize(self.pruning, self.tuning.assign(time_B8=[22, 18]))

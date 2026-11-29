from unittest import TestCase

from evaluate_catboost_tuning import BASELINE, grid, stable_vs_baseline


class CatBoostTuningTests(TestCase):
    def test_grid_contains_the_original_recipe_and_all_12_settings(self):
        cases = grid(False)
        self.assertEqual(len(cases), 12)
        self.assertEqual(len({tuple(sorted(case.items())) for case in cases}), 12)
        self.assertIn(BASELINE, cases)
        self.assertEqual({(p["learning_rate"], p["iterations"]) for p in cases}, {(0.03, 800), (0.05, 500)})
        self.assertTrue(all(case["iterations"] == 2 for case in grid(True)))

    def test_promotion_requires_pooled_and_paired_fold_improvement_in_both_splits(self):
        def trial(overall, per_fold):
            return {"wmape_pct": overall, "folds": [{"wmape_pct": value} for value in per_fold]}

        before = trial(4.1, (4.0, 4.1, 4.2))
        after = trial(4.08, (3.95, 4.08, 4.21))
        weak = trial(4.097, (3.99, 4.09, 4.21))
        one_fold = trial(4.08, (3.9, 4.11, 4.21))
        self.assertTrue(stable_vs_baseline(before, after, before, after))
        self.assertFalse(stable_vs_baseline(before, after, before, weak))
        self.assertFalse(stable_vs_baseline(before, one_fold, before, after))

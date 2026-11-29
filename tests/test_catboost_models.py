import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

from src.catboost_models import MODEL_TARGETS, TargetTransform, fit_model, load_model


class CatBoostModelTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        index = pd.Index([f"tap-{i}" for i in range(96)])
        self.X = pd.DataFrame(rng.normal(size=(96, 4)), index=index, columns=list("abcd"))
        self.y = pd.DataFrame(
            {"tap_iron": 100 + self.X.a * 2, "tap_time_len": 40 + self.X.b}, index=index
        )

    def test_target_scales_and_round_trip(self):
        train, val = self.y.iloc[:64], self.y.iloc[64:]
        transform = TargetTransform.fit("D", train)
        y_encoded = transform.transform(train)
        np.testing.assert_allclose(y_encoded.mean(axis=0), 0.0, atol=1e-12)
        np.testing.assert_allclose(y_encoded.std(axis=0), [1, 1, math.sqrt(0.5)])
        np.testing.assert_allclose(transform.mean[1], np.log(train.tap_time_len).mean())
        np.testing.assert_allclose(transform.mean[2], (train.tap_iron / train.tap_time_len).mean())
        restored = transform.inverse(transform.transform(val), val.index)
        np.testing.assert_allclose(restored.tap_iron, val.tap_iron)
        np.testing.assert_allclose(restored.tap_time_len, val.tap_time_len)
        np.testing.assert_allclose(restored.tap_rate, val.tap_iron / val.tap_time_len)

    def test_reject_invalid_training_data(self):
        with self.assertRaisesRegex(ValueError, "index-aligned"):
            fit_model("C", self.X, self.y.iloc[::-1], iterations=2)
        y = self.y.copy()
        y.iloc[0, 1] = 0.0
        with self.assertRaisesRegex(ValueError, "positive"):
            TargetTransform.fit("D", y)

    def test_training_applies_explicit_hyperparameters(self):
        for config, loss in (("A", "RMSE"), ("D", "MultiRMSE")):
            with self.subTest(config=config):
                fitted = fit_model(config, self.X, self.y, iterations=5, depth=4,
                                   learning_rate=0.03, l2_leaf_reg=8)
                params = fitted.model.get_all_params()
                self.assertEqual(fitted.model.tree_count_, 5)
                self.assertEqual(params["depth"], 4)
                self.assertAlmostEqual(params["learning_rate"], 0.03)
                self.assertEqual(params["l2_leaf_reg"], 8)
                self.assertEqual(params["loss_function"], loss)

    def test_all_configurations_train_and_reload(self):
        fitted_parameters = []
        with tempfile.TemporaryDirectory() as tmp:
            for config, outputs in MODEL_TARGETS.items():
                with self.subTest(config=config):
                    learner = fit_model(config, self.X.iloc[:72], self.y.iloc[:72], iterations=3)
                    fitted_parameters.append(learner.model.get_all_params())
                    val = self.X.iloc[72:]
                    original = learner.predict(val)
                    self.assertEqual(tuple(original), outputs)
                    self.assertTrue(original.index.equals(val.index))
                    self.assertTrue(np.isfinite(original.to_numpy()).all())
                    folder = Path(tmp) / config
                    learner.save(folder)
                    reloaded = load_model(folder)
                    pd.testing.assert_frame_equal(original, reloaded.predict(val), check_exact=True)
                    with self.assertRaisesRegex(ValueError, "feature names/order"):
                        reloaded.predict(val[val.columns[::-1]])
        for key in (
            "bootstrap_type", "subsample", "depth", "learning_rate", "iterations",
            "leaf_estimation_method", "leaf_estimation_iterations", "random_seed", "l2_leaf_reg",
        ):
            self.assertEqual(len({params[key] for params in fitted_parameters}), 1, key)


if __name__ == "__main__":
    unittest.main()

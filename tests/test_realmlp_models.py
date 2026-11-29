import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd
from pytabkit.models.training.lightning_modules import TabNNModule

from src.catboost_models import MODEL_TARGETS
from src.realmlp_models import fit_model, load_model


class RealMLPTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        self.X = pd.DataFrame(rng.normal(size=(48, 3)), columns=["pressure", "flow", "temperature"])
        self.y = pd.DataFrame({
            "tap_iron": 500 + 20 * self.X.pressure,
            "tap_time_len": 100 + 8 * self.X.flow,
        })

    def test_configurations_fit_all_training_rows_and_reload(self):
        train, valid = self.X.iloc[:36], self.X.iloc[36:]
        compile_model = TabNNModule.compile_model
        observed = []

        def record_splits(module, dataset, splits, resources):
            for split in splits:
                self.assertIsNone(split.val_idxs)
                self.assertEqual(split.train_idxs.sort(dim=-1).values.tolist(), [list(range(len(train)))])
                observed.append(module.progress.max_epochs)
            return compile_model(module, dataset, splits, resources)

        with TemporaryDirectory() as tmp, patch.object(TabNNModule, "compile_model", new=record_splits):
            for config in MODEL_TARGETS:
                with self.subTest(config=config):
                    fitted = fit_model(config, train, self.y.loc[train.index], epochs=2, device="cpu")
                    params = fitted.model.get_params()
                    self.assertEqual(params["train_metric_name"], "mse")
                    self.assertEqual(params["num_emb_type"], "pbld")
                    self.assertFalse(params["normalize_output"])
                    original = fitted.predict(valid)
                    self.assertEqual(tuple(original.columns), MODEL_TARGETS[config])
                    self.assertTrue(original.index.equals(valid.index))
                    self.assertTrue(np.isfinite(original.to_numpy()).all())
                    model_path = Path(tmp) / config
                    fitted.save(model_path)
                    stored = json.loads((model_path / "targets.json").read_text(encoding="utf-8"))
                    effective = stored["effective_parameters"]
                    self.assertGreater(effective["plr_sigma"], 0)
                    self.assertGreater(effective["lr"], 0)
                    restored = load_model(model_path)
                    pd.testing.assert_frame_equal(original, restored.predict(valid), check_exact=True)
                    with self.assertRaisesRegex(ValueError, "feature names/order"):
                        restored.predict(valid.loc[:, valid.columns[::-1]])
            self.assertEqual(observed, [2] * len(MODEL_TARGETS))


if __name__ == "__main__":
    unittest.main()

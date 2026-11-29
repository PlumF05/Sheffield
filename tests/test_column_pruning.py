from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from evaluate_column_pruning import retain_columns, run
from src.data import FEATURE_COLUMNS


class ColumnPruningTests(unittest.TestCase):
    def test_rank_ties_and_feature_order(self):
        importance = np.zeros(len(FEATURE_COLUMNS))
        importance[4] = importance[7] = 1
        importance[-1] = 2
        self.assertEqual(retain_columns(importance, 2), [FEATURE_COLUMNS[4], FEATURE_COLUMNS[-1]])
        importance[0] = np.nan
        with self.assertRaises(ValueError):
            retain_columns(importance, 2)

    def test_only_confirmed_candidate_reaches_holdout(self):
        data = pd.DataFrame({"sample_id": list("abcd")})
        splits = pd.DataFrame({"split": ["development"] * 3 + ["holdout"], "fold": [0, 1, 2, -1]})
        protocol = {"data_sha256": {}, "split_sha256": "split"}
        selected = {"iron_source": "D", "time_source": "B"}
        with TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "selection.json").write_text("{}", encoding="utf-8")
            args = Namespace(data_dir=path, stage1_dir=path, smoke=False)
            with (
                patch("evaluate_column_pruning.load_protocol", return_value=(data, splits, protocol, selected)),
                patch("evaluate_column_pruning.make_confirmation_folds", return_value=splits["fold"].iloc[:3]),
                patch("evaluate_column_pruning.development_comparison",
                      side_effect=[False, True, False, True, True]) as compare,
                patch("evaluate_column_pruning.evaluate_holdout") as evaluate,
            ):
                run(args, path)
                self.assertEqual(compare.call_count, 5)
                dev, holdout, _, confirmed, _ = evaluate.call_args.args
                self.assertEqual(dev["sample_id"].tolist(), list("abc"))
                self.assertEqual(holdout["sample_id"].tolist(), ["d"])
                self.assertEqual(confirmed, {"time": 8})

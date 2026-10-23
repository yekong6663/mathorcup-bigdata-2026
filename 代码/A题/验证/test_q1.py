"""验证连接、折内统计、实体隔离和评分状态，不依赖比赛性能数值。"""
from pathlib import Path
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 数据处理.准备数据 import align_samples
from 评分预测.基线流程 import TrainingQuantileClipper, long_predictions, make_model, mask_observed, split_indices, tune


class Q1InvariantTests(unittest.TestCase):
    def test_alignment_uses_key_not_row_position(self):
        x = pd.DataFrame({"beer": ["b", "a"], "tasting_category_fine": ["s", "t"], "chem": [2, 1]})
        y = pd.DataFrame({"beer": ["a", "b"], "tasting_category_fine": ["t", "s"], "target": [10, 20]})
        xx, yy = align_samples(x, y, "beer")
        self.assertEqual(xx.chem.tolist(), [1, 2])
        self.assertEqual(yy.target.tolist(), [10, 20])
        with self.assertRaises(ValueError):
            align_samples(pd.concat([x, x.iloc[[0]]]), y, "beer")
        y.loc[0, "tasting_category_fine"] = "wrong"
        with self.assertRaises(ValueError):
            align_samples(x, y, "beer")

    def test_imputer_and_scaler_do_not_learn_validation_values(self):
        model = make_model({"family": "ridge", "alpha": 1, "indicator": True})
        X = np.array([[1., 2.], [3., 4.], [np.nan, 6.]])
        model.fit(X, np.array([[0.], [1.], [2.]]))
        stats = model.named_steps["imputer"].statistics_.copy()
        mean = model.named_steps["scaler"].mean_.copy()
        prediction = model.predict(np.array([[1e6, np.nan], [np.nan, -1e6]]))
        np.testing.assert_equal(stats, [2., 4.])
        np.testing.assert_equal(model.named_steps["imputer"].statistics_, stats)
        np.testing.assert_equal(model.named_steps["scaler"].mean_, mean)
        self.assertTrue(np.isfinite(prediction).all())

    def test_grouped_outer_and_inner_folds_are_isolated(self):
        groups = np.repeat(np.arange(15), 2)
        seen = np.zeros(len(groups), int)
        for train, valid in split_indices(len(groups), groups, 5, 22):
            self.assertFalse(set(groups[train]) & set(groups[valid]))
            seen[valid] += 1
            for it, iv in split_indices(len(train), groups[train], 3, 33):
                self.assertFalse(set(groups[train[it]]) & set(groups[train[iv]]))
                self.assertFalse(set(train[it]) & set(valid))
                self.assertFalse(set(train[iv]) & set(valid))
        np.testing.assert_equal(seen, np.ones(len(groups)))

    def test_masking_preserves_truth_and_existing_missing(self):
        X = np.arange(100, dtype=float).reshape(10, 10)
        X[0, 0] = np.nan
        copied = X.copy()
        masked, count = mask_observed(X, 0.2, 42)
        np.testing.assert_equal(X, copied)
        self.assertEqual(count, 20)
        self.assertEqual(np.isnan(masked).sum(), 21)
        np.testing.assert_equal(masked, mask_observed(X, 0.2, 42)[0])

    def test_no_unverified_raw_scores_or_supervision_are_created(self):
        frame = long_predictions(["beer1"], ["A_test"], np.array([[0.7]]), "outer_oof", "test")
        self.assertTrue(frame.prediction_0_6.isna().all())
        self.assertEqual(len(frame), 3)
        self.assertTrue(frame.loc[frame.scale_status.eq("no_supervision"), "prediction_z"].isna().all())

    def test_quantile_clipping_is_train_only_and_keeps_binary_flags(self):
        X = np.column_stack([np.arange(200, dtype=float), np.zeros(200)])
        X[0, 1] = 1
        clipper = TrainingQuantileClipper().fit(X)
        upper = clipper.upper_bounds_.copy()
        result = clipper.transform(np.array([[1e9, 1.]]))
        self.assertAlmostEqual(result[0, 0], 197.01)
        self.assertEqual(result[0, 1], 1)
        np.testing.assert_equal(clipper.upper_bounds_, upper)

    def test_inner_selection_can_learn_a_known_linear_signal(self):
        rng = np.random.default_rng(123)
        X = rng.normal(size=(60, 5))
        Y = (3 * X[:, 0] - 2 * X[:, 1]).reshape(-1, 1)
        config = {"inner_folds": 3, "ridge_alphas": [0.1, 10], "pls_components": [2],
                  "missing_indicator_variants": [False]}
        spec, _, records, _ = tune(X, Y, np.arange(len(X)), np.array([True]), config, 123)
        self.assertIn(spec["family"], ("ridge", "pls"))
        best = min(r["primary_mae"] for r in records)
        median = next(r["primary_mae"] for r in records if r["family"] == "median")
        self.assertLess(best, median * 0.1)


if __name__ == "__main__":
    unittest.main()

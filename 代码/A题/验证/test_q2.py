"""针对身份、排除规则、缺失/常数列系数和相关组的独立小样本检查。"""
from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from 图解释.身份与图 import canonical, repair_name, components
from 图解释.关键因素 import coefficient_matrix, top_three, jaccard
from 评分预测.基线流程 import make_model

class Q2Tests(unittest.TestCase):
    def test_greek_identity_not_positional_guess(self):
        self.assertEqual(repair_name("Î±-pinene"), "α-pinene")
        self.assertEqual(canonical("α-pinene"), canonical("alpha pinene"))
        self.assertNotEqual(canonical("α-pinene"), canonical("β-pinene"))

    def test_exclusion_and_sign_independent_ranking(self):
        coef = np.array([[1000., 1000.], [-5., 2.], [2., -9.], [3., 3.]])
        top = top_three(coef, np.array([False, True, True, True]))
        np.testing.assert_equal(top, [[1, 3, 2], [2, 3, 1]])
        self.assertEqual(jaccard([1, 2, 3], [2, 3, 4]), .5)

    def test_coefficient_identity_survives_missing_flags_and_constants(self):
        rng = np.random.default_rng(8)
        X = rng.normal(size=(90, 4)); X[:, 1] = 7; X[::3, 2] = np.nan
        Y = np.column_stack([3 * X[:, 0], -2 * X[:, 3]])
        model = make_model({"family": "ridge", "alpha": .1, "indicator": True, "clip_quantiles": [.01, .99]}).fit(X, Y)
        coef = coefficient_matrix(model, ["a", "constant", "missing", "d"], 2)
        np.testing.assert_equal(coef[1], 0)
        self.assertEqual(np.argmax(np.abs(coef[:, 0])), 0)
        self.assertEqual(np.argmax(np.abs(coef[:, 1])), 3)
        self.assertLess(coef[3, 1], 0)

    def test_components_are_transitive_not_pairwise_cliques(self):
        labels, groups = components(np.array([[1, .9, .4, 0], [.9, 1, -.9, 0], [.4, -.9, 1, 0], [0, 0, 0, 1]]), .85)
        self.assertEqual(groups, [[0, 1, 2], [3]])

if __name__ == "__main__":
    unittest.main()

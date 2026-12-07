"""Tests of the range table and the constant baselines (synthetic data)."""

import pathlib
import sys
import unittest

import numpy as np
import pandas as pd

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))

from ranges import constant_baseline, range_table, rmse, split_of  # noqa: E402


def frame(component, unit, train, test):
    rows = [("d", "vp_training", i, "L1", component, v, unit, "recorded") for i, v in enumerate(train)]
    rows += [("t", "vp_testing", i, "L1", component, v, unit, "recorded") for i, v in enumerate(test)]
    return pd.DataFrame(rows, columns=["demo", "group", "frame", "level", "component",
                                       "value", "unit", "source"])


class TestRanges(unittest.TestCase):

    def test_split_of_ten(self):
        self.assertEqual([split_of(i, 10) for i in range(10)],
                         ["sp_training"] * 4 + ["vp_training"] * 4 + ["vp_testing"] * 2)

    def test_baselines(self):
        train = pd.Series([0.0, 1.0, 1.0, 10.0])
        self.assertAlmostEqual(constant_baseline(train, "mean"), 3.0)
        self.assertAlmostEqual(constant_baseline(train, "median"), 1.0)
        self.assertAlmostEqual(rmse([1.0, 3.0], 2.0), 1.0)
        with self.assertRaises(ValueError):
            constant_baseline(train, "mode")

    def test_flags_and_rmse(self):
        df = pd.concat([
            frame("still", "deg", [5.0] * 50, [5.0] * 10),
            frame("small", "deg", np.linspace(0, 2, 50), np.linspace(0, 2, 10)),
            frame("wide", "deg", np.linspace(0, 90, 50), np.linspace(0, 120, 10)),
        ])
        t = range_table(df).set_index("component")
        self.assertEqual(t.loc["still", "flag"], "static")
        self.assertEqual(t.loc["small", "flag"], "narrow")
        self.assertEqual(t.loc["wide", "flag"], "moving")
        self.assertAlmostEqual(t.loc["still", "rmse_mean"], 0.0)
        self.assertAlmostEqual(t.loc["wide", "mean"], 45.0)
        # 3 of the 10 test frames (93.3, 106.7, 120) are above the training range
        self.assertAlmostEqual(t.loc["wide", "test_outside"], 0.3)
        test = np.linspace(0, 120, 10)
        self.assertAlmostEqual(t.loc["wide", "rmse_mean"], rmse(test, 45.0))
        self.assertAlmostEqual(t.loc["wide", "nrmse_mean"], rmse(test, 45.0) / 90.0)

    def test_n_train(self):
        df = frame("wide", "deg", np.linspace(0, 90, 500), np.linspace(0, 90, 10))
        t = range_table(df, n_train=100)
        self.assertTrue(0 <= t.loc[0, "mean"] <= 90)


if __name__ == "__main__":
    unittest.main()

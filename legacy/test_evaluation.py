import itertools
import unittest

import numpy as np

from evaluation import metrics, simulate, splits
from features import bars, simulate_data, targets


class Evaluation(unittest.TestCase):
    def setUp(self):
        self.df = targets(bars(simulate_data(30), 15), 15, 4, 1).dropna()

    def test_purge(self):
        parts, folds = splits(self.df, 15, 32)
        for a, b in list(itertools.pairwise(parts)) + folds:
            self.assertLess(self.df.target_end.iloc[a].max(), self.df.index[b[0]])
        for a, b in folds:
            self.assertLess(b.max(), parts[2][0])

    def test_sequence_gap(self):
        df = self.df.drop(self.df.index[199])
        parts, _ = splits(df, 15, 32)
        self.assertFalse(np.isin(np.arange(199, 230), parts[0]).any())

    def test_exit_only(self):
        d = self.df.iloc[:9]
        sim, ledger, curve, flags = simulate(d, np.ones(9), 0.001, True)
        self.assertEqual(sim["trades"], 2)
        self.assertEqual(flags.tolist(), [1, 0, 0, 0, 0, 1, 0, 0, 0])
        self.assertTrue((curve.equity.iloc[:5] == 1).all())
        self.assertEqual(curve.index[-1], ledger.exit.iloc[-1])
        self.assertAlmostEqual(
            curve.equity.iloc[5], 1 + d.target_return.iloc[0] - 0.001
        )

    def test_spot_no_shorts(self):
        s, _, _, _ = simulate(self.df, -np.ones(len(self.df)), 0.001, True)
        self.assertEqual(s["trades"], 0)
        self.assertEqual(s["net_return"], 0)

    def test_missing_test_class(self):
        result = metrics(np.array([1, 1]), np.array([[0.1, 0.8, 0.1], [0.2, 0.7, 0.1]]))
        self.assertAlmostEqual(result["ece_10"], 0.25)
        self.assertEqual(result["accuracy"], 1.0)

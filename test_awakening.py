"""Checks that can be run offline without market data or a GPU."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from features import bars, predictors, simulate_data
from infer import scale_probability
from market import utc
from risk import account, decision_table, paths
from study import REGIMES, config, make_frame, regimes, split


class Chronology(unittest.TestCase):
    def test_closed_history_only(self):
        raw = simulate_data(20)
        c = config()
        c["frames"] = [15, 60]

        def make():
            return make_frame(c, "BTCUSDT", {t: bars(raw, t) for t in c["frames"]})

        before = make()
        t = raw.index[20055]
        raw.loc[t:] = raw.loc[t:] * 1.7
        after = make()
        keys = predictors(before) + ["ready", "regime"]
        self.assertTrue(before.loc[t, "ready"])
        pd.testing.assert_frame_equal(before.loc[:t, keys], after.loc[:t, keys])
        self.assertFalse(
            {
                "entry_price",
                "target_return",
                "exit_price",
                "target_end",
                "y",
                "regime",
            }
            & set(predictors(before))
        )

    def test_strict_purge(self):
        dates = pd.date_range("2024-01-01", "2025-04-01", freq="h", tz="UTC")
        df = pd.DataFrame(
            {"ready": True, "target_end": dates + pd.Timedelta(hours=5)}, index=dates
        )
        blocks = split(df, "2025-01-01", "2025-04-01")
        for i in range(4):
            self.assertLess(
                df.target_end.iloc[blocks[i][-1]], df.index[blocks[i + 1][0]]
            )
        self.assertEqual(df.index[blocks[-1][0]], utc("2025-01-01"))
        self.assertLess(df.target_end.iloc[blocks[-1][-1]], utc("2025-04-01"))

    def test_missing_history_and_label(self):
        raw = simulate_data(6)
        t = raw.index[-300]
        b = bars(raw.drop(t), 15)
        c = config()
        c["frames"] = [15]
        df = make_frame(c, "BTCUSDT", {15: b})
        self.assertTrue(pd.isna(df.loc[t, "target_end"]))
        self.assertTrue(df.loc[t, "ready"])
        self.assertFalse(df.loc[t + pd.Timedelta(minutes=30), "ready"])

    def test_regimes_causal(self):
        b = bars(simulate_data(50), 15)
        a = regimes(b, 15)
        self.assertEqual(set(a.dropna()), set(REGIMES))
        pd.testing.assert_series_equal(a.iloc[:2000], regimes(b.iloc[:2000], 15))

    def test_temperature_preserves_rank(self):
        p = np.array([[0.1, 0.7, 0.2], [0.3, 0.2, 0.5]])
        softened = scale_probability(p, 2.0)
        np.testing.assert_allclose(softened.sum(1), 1)
        np.testing.assert_equal(p.argmax(1), softened.argmax(1))
        self.assertTrue((softened.max(1) < p.max(1)).all())

    def test_coverage_differs_from_trade_rate(self):
        d = pd.DataFrame({"y": [1, 2]})
        z = decision_table(d, np.array([[0.1, 0.8, 0.1], [0.34, 0.33, 0.33]]), 0.55)
        self.assertEqual(z["0.5500"]["coverage"], 0.5)
        self.assertEqual(z["0.5500"]["directional"], 0)

    def test_no_silent_cuda_fallback(self):
        from engine import hardware

        with (
            patch("torch.cuda.is_available", return_value=False),
            self.assertRaises(RuntimeError),
        ):
            hardware("cuda")


class Trading(unittest.TestCase):
    def setUp(self):
        t = pd.date_range("2025-01-01", periods=6, freq="min", tz="UTC")
        self.d = pd.DataFrame(
            {
                "entry_time": t[1:3],
                "target_end": t[4:6],
                "entry_price": [100.0, 100.0],
                "exit_price": [100.0, 100.0],
                "regime": "Bullish",
            },
            index=t[:2],
        )
        self.m = pd.DataFrame(
            {
                "open": 100.0,
                "high": [100, 110, 102, 103, 999, 101],
                "low": [100, 90, 85, 98, 1, 97],
            },
            index=t,
        )

    def test_intratrade_loss_and_exit_exclusion(self):
        trades = paths(self.d, self.m, np.array([1, 1]), True)
        self.assertEqual(len(trades), 1)
        r, ledger, _, _ = account(trades, 0, self.d)
        self.assertEqual(r["net_return"], 0)
        self.assertAlmostEqual(r["max_drawdown"], 85 / 110 - 1)
        self.assertAlmostEqual(ledger[0]["mae"], -0.15)

    def test_short_reverse(self):
        t = paths(self.d, self.m, np.array([-1, 0]), False)
        self.assertAlmostEqual(account(t, 0, self.d)[0]["worst_trade_mae"], -0.1)
        self.assertEqual(paths(self.d, self.m, np.array([-1, 0]), True), [])

    def test_one_cost_charge(self):
        t = paths(self.d, self.m, np.array([1, 0]), True)
        self.assertAlmostEqual(account(t, 0.001, self.d)[0]["net_return"], -0.001)

    def test_incomplete_path(self):
        with self.assertRaises(ValueError):
            paths(self.d, self.m.drop(self.m.index[2]), np.array([1, 0]), True)

    def test_zero_trades(self):
        result, events, eq, dd = account([], 0, self.d)
        self.assertEqual(events, [])
        self.assertEqual(result["max_drawdown"], 0)
        self.assertEqual(eq, [1.0])
        self.assertEqual(dd, [0.0])


class Restart(unittest.TestCase):
    def test_neural_restart_matches_uninterrupted_training(self):
        import torch

        from engine import Progress
        from neural import sequence

        torch.set_num_threads(1)
        c = config()
        c.update(seq=4, batch=32, width=8)
        x = np.random.default_rng(8).normal(size=(270, 5)).astype("float32")
        y = np.arange(len(x)) % 3
        parts = [
            np.arange(5, 130),
            np.arange(130, 160),
            np.arange(160, 190),
            np.arange(190, 220),
            np.arange(220, 270),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a"
            b = Path(tmp) / "b"
            a.mkdir()
            b.mkdir()
            for name in ["ORACLE", "PROPHET"]:

                def run(folder, epochs, name=name):
                    return sequence(
                        name,
                        c,
                        x,
                        y,
                        parts,
                        8,
                        epochs,
                        folder,
                        Progress(folder, "cpu", 3),
                    )

                _, _, ref = run(a, 2)
                run(b, 1)
                res, _, after = run(b, 2)
                self.assertEqual(len(res["history"]), 2)
                for z, q in zip(ref, after):
                    np.testing.assert_allclose(z, q, atol=1e-7)

    def test_expired_clock(self):
        from engine import Progress

        p = Progress(Path("."), "cpu", -1)
        with self.assertRaises(TimeoutError):
            p.check()

    def test_export_integrity(self):
        from engine import seal

        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp)
            (dest / "bundle").mkdir()
            for part in [
                "done.json",
                "predictions.parquet",
                "bundle/model.json",
                "bundle/weights.npz",
                "bundle/scout-lite.json",
                "bundle/example.json",
            ]:
                (dest / part).write_text("trial")
            seal(dest)
            (dest / "predictions.parquet").write_text("modified")
            with self.assertRaises(ValueError):
                seal(dest)

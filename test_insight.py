import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from atlas import aggregate, compute, cross, pivots, validate
from ascension import select
from engine import recommend, hardware
from insight import budget, reserve
from research import availability, sample_weights, targets
from features import targets as execution
from neural import Oracle, Prophet
from infer import oracle, prophet, Bundle
from study import labels
from sentinel.db import local
from pce_archive import parse


def sample(n=900):
    t = pd.date_range("2024-01-01 00:15", periods=n, freq="15min", tz="UTC")
    x = np.random.default_rng(2).normal(0, 0.2, n + 1).cumsum() + 100
    return pd.DataFrame(
        dict(
            open=x[:-1],
            close=x[1:],
            high=np.maximum(x[1:], x[:-1]) + 0.1,
            low=np.minimum(x[1:], x[:-1]) - 0.1,
            volume=100 + x[1:],
        ),
        index=t,
    )


class Atlas(unittest.TestCase):
    def test_future(self):
        b = sample()
        # New candles must not change the prefix, including pending higher frames.
        a = compute(b.iloc[:707])
        pd.testing.assert_frame_equal(compute(b).iloc[:707], a)
        self.assertFalse(np.isinf(a.to_numpy()).any())

    def test_pivot(self):
        b = sample(8)
        b.high = [1, 2, 5, 2, 1, 1, 2, 2]
        p, _ = pivots(b, 2)
        self.assertTrue(p.iloc[:4].isna().all())
        self.assertEqual(p.iloc[4], 5)

    def test_no_incomplete(self):
        b = sample()
        self.assertEqual(
            aggregate(b, 15, 10080).index[0], pd.Timestamp("2024-01-08", tz="UTC")
        )
        self.assertTrue(aggregate(b.drop(b.index[104]), 15, 10080).empty)
        self.assertEqual(aggregate(b, 15, 60).iloc[0].close, b.close.iloc[3])
        self.assertTrue(aggregate(b.iloc[:3], 15, 60).empty)

    def test_cross(self):
        b = sample()
        y = b.close.iloc[::4]
        x = cross(b.close, y, ttl=15)
        self.assertTrue(np.isnan(x.value.iloc[2]))
        self.assertEqual(x.value.iloc[1], y.iloc[0])
        pd.testing.assert_frame_equal(cross(b.close[:325], y[:82]), x[:325])

    def test_sealed(self):
        b = sample()
        b.index = b.index + pd.DateOffset(years=2)
        with self.assertRaises(ValueError):
            validate(b)

    def test_match(self):
        b = sample().drop(sample().index[255])
        x = np.ones((len(b), 2))
        windows = [
            select(b, x, [np.arange(len(b))], max(96, n))[0] for n in [8, 32, 64, 96]
        ]
        for ix in windows:
            np.testing.assert_array_equal(windows[0], ix)
            self.assertNotIn(349, ix)
            self.assertIn(350, ix)

    def test_gap_fill(self):
        b = sample(50)
        b.loc[b.index[30:33], ["high", "low", "close", "open"]] = [
            [111, 110, 110, 110],
            [110, 106, 107, 109],
            [109, 95, 98, 107],
        ]
        x = compute(b, ["liquidity"])
        self.assertTrue(x.a_liquidity_bull_gap.iloc[30])
        self.assertTrue(x.a_liquidity_bull_filled.iloc[32])

    def test_alignment(self):
        b = sample(40)
        x = compute(b, ["alignment"])
        self.assertTrue(np.isnan(x.a_alignment_60.iloc[2]))
        self.assertTrue(np.isfinite(x.a_alignment_60.iloc[3]))


class Research(unittest.TestCase):
    def test_multitask(self):
        b = sample()
        y = execution(b, 15, 4, 1)
        y["ready"] = y.target_end.notna()
        t = targets(b, y, 4, 1)
        self.assertAlmostEqual(
            t.iloc[0].mae,
            (min(b.low.iloc[2:6].min(), b.open.iloc[6]) / b.open.iloc[2] - 1) * 100,
        )
        self.assertTrue(t.tail(6).isna().all().all())
        y.iloc[4, y.columns.get_loc("target_end")] += pd.Timedelta("15min")
        with self.assertRaises(ValueError):
            targets(b, y, 4, 1)

    def test_classes(self):
        y = labels(
            pd.DataFrame(dict(target_return=[-0.003, -0.0022, 0, 0.0022, 0.003])),
            0.0022,
        )
        self.assertEqual(y.tolist(), [0, 1, 1, 1, 2])
        w = sample_weights(y, np.arange(5), dict(loss="weighted"))
        np.testing.assert_allclose(w * np.bincount(y), np.ones(3) * 5 / 3)

    def test_missing(self):
        x = pd.DataFrame(
            dict(s_a=[None, None, 4], s_a_missing=[1, 1, 0], s_b=[4, 4, 4]),
            index=sample(3).index,
        )
        d = availability(x, [np.arange(2)])["fit"]
        self.assertEqual(
            [e["kind"] for e in d.values()], ["unavailable", "mask", "flat"]
        )

    def test_bea(self):
        s = "EMBARGOED UNTIL RELEASE AT 8:30 a.m. EST, Thursday, February 29, 2024 Personal Income and Outlays, January 2024 From the preceding month, the PCE price index for January increased 0.3 percent. Excluding food and energy, the PCE price index increased 0.4 percent."
        self.assertEqual(
            parse(s, "January 2024")["anchor"], local("2024-02-29", "08:30")
        )
        with self.assertRaises(ValueError):
            parse(s.replace("EST", "EDT"), "January 2024")

    def test_gpu(self):
        self.assertFalse(hardware("cpu")["fp16"])
        c = dict(seq=384, layers=2, heads=4, ORACLE=168, PROPHET=244, batch=128)
        self.assertEqual(recommend(c, 120, 40000, 1024)["batch"], 0)
        self.assertGreater(recommend(c, 120, 40000, 6 * 2**30)["batch"], 0)
        with (
            patch("torch.cuda.is_available", return_value=False),
            self.assertRaises(RuntimeError),
        ):
            hardware("cuda")

    def test_free_compute_opt_in(self):
        cfg = dict(hourly_usd=0, prior_usd=0, minutes=5, budget_usd=10)
        with self.assertRaises(ValueError):
            budget(cfg, 0, False)
        self.assertEqual(budget(dict(cfg, free_compute=True), 0, False), (0, 0, 5))

    def test_budget(self):
        c = dict(hourly_usd=2, prior_usd=3, minutes=120, budget_usd=10)
        self.assertEqual(budget(c, 6, False), (2, 9, 30))
        with self.assertRaises(ValueError):
            budget(c, 7, False)
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            with reserve(root, c, False):
                self.assertEqual(
                    json.loads((root / "compute.json").read_text())[0]["usd"], 4
                )
            self.assertLess(
                json.loads((root / "compute.json").read_text())[0]["usd"], 1
            )

    def test_gru_sine(self):
        torch.manual_seed(1)
        torch.set_num_threads(1)
        x = torch.randn(1, 32, 6)
        for cls, fn in [(Oracle, oracle), (Prophet, prophet)]:
            m = cls(
                6,
                16,
                32,
                cfg={
                    "cell": "gru",
                    "oracle_norm": True,
                    "position": "sinusoidal",
                    "tasks": {"return": 0.1},
                },
            ).eval()
            with torch.no_grad():
                y, aux = m(x, True)
                self.assertEqual(aux.shape, (1, 1))
                z = fn(x[0].numpy(), {k: v.numpy() for k, v in m.state_dict().items()})
                np.testing.assert_allclose(
                    z, y[0].softmax(0).numpy(), rtol=0, atol=2e-5
                )
                self.assertFalse(torch.equal(y, m(x.flip(1))))

    def test_order(self):
        with tempfile.TemporaryDirectory() as t:
            (Path(t) / "model.json").write_text('{"order":["BUY","WAIT","SELL"]}')
            with self.assertRaises(ValueError):
                Bundle(t)


if __name__ == "__main__":
    unittest.main()

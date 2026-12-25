import hashlib
import io
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import market as m
from features import (
    aligned,
    bars,
    dataset,
    feats,
    predictors,
    sessions,
    simulate_data,
    targets,
)


class Market(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        setter = patch.object(m, "ROOT", root)
        setter.start()
        self.addCleanup(setter.stop)
        self.root = root
        self.start = m.utc("2024-01-01")

    def archive(self, stamp):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as f:
            f.writestr("BTCUSDT-1m-2024-01.csv", f"{stamp},1,2,1,2,3,0,0,0,0,0,0\n")
        data = buf.getvalue()
        return [hashlib.sha256(data).hexdigest().encode(), data]

    def test_malformed_timestamp(self):
        with (
            patch.object(m, "get", side_effect=self.archive("broken")),
            self.assertRaises(ValueError),
        ):
            m.binance("BTCUSDT", self.start)

    def test_checksum(self):
        with (
            patch.object(m, "get", side_effect=[b"bad", b"bad"]),
            self.assertRaisesRegex(ValueError, "SHA256"),
        ):
            m.binance("BTCUSDT", self.start)

    def test_resume_and_repair(self):
        args = ["BTCUSDT", "2024-01-01", "2024-01-02"]
        with patch.object(
            m, "get", side_effect=self.archive("1704067200000") * 2
        ) as get:
            m.download(*args)
            m.download(*args)
            self.assertEqual(get.call_count, 2)
            p = next(self.root.rglob("*.parquet"))
            self.assertEqual(m.checked(p)["absent_minutes"], 1439)
            p.write_bytes(b"invalid")
            with self.assertRaises(ValueError):
                list(m.partitions(args[0]))
            m.download(*args)
            self.assertEqual(get.call_count, 4)

    def test_csv_overlap(self):
        p = self.root / "source.csv"
        raw = simulate_data(1)
        raw.to_csv(p, index_label="timestamp")
        m.import_files("XAUUSD", [p])
        raw.iloc[:20].to_csv(p, index_label="timestamp")
        m.import_files("XAUUSD", [p])
        self.assertEqual(len(next(m.partitions("XAUUSD"))[1]), 1440)
        raw["close"] *= 1.0001
        raw.to_csv(p, index_label="timestamp")
        m.import_files("XAUUSD", [p])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            list(m.partitions("XAUUSD"))

    def test_incomplete_volume(self):
        d = simulate_data(1)
        d.loc[d.index[0], "volume"] = np.nan
        self.assertTrue(pd.isna(bars(d, 5).iloc[0].volume))
        d.loc[d.index[0], "volume"] = np.inf
        with self.assertRaises(ValueError):
            m.verify_index(d)

    def test_strict_expiry(self):
        f = pd.DataFrame({"x": [1]}, index=[self.start])
        out = aligned(f, pd.date_range(self.start, periods=5, freq="15min"), 60)
        self.assertEqual(out.x.count(), 4)
        self.assertTrue(pd.isna(out.x.iloc[-1]))

    def test_no_midnight_loss(self):
        raw = simulate_data(2)
        for tf in [5, 15, 30, 60, 240, 1440]:
            self.assertEqual(len(bars(raw, tf)), 2880 // tf)

    def test_delayed_label_gap(self):
        d = bars(simulate_data(1), 15)
        lab = targets(d, 15, 4, 1)
        self.assertEqual(lab.entry_price.iloc[0], d.open.iloc[2])
        self.assertEqual(lab.target_end.iloc[0], d.index[5])
        self.assertTrue(
            pd.isna(targets(d.drop(d.index[4]), 15, 4, 1).target_return.iloc[0])
        )
        self.assertTrue(lab.target_return.tail(6).isna().all())

    def test_dst(self):
        ix = pd.to_datetime(["2024-03-08 12:00Z", "2024-03-11 12:00Z"])
        self.assertEqual(sessions(ix).session_ny.tolist(), [0, 1])

    def test_causal_prefix(self):
        s = simulate_data(14)
        a = dataset(s, 15, 4, [15, 60])
        t = a.index[100]
        s.loc[t:, ["open", "high", "low", "close", "volume"]] *= 2
        b = dataset(s, 15, 4, [15, 60])
        pd.testing.assert_frame_equal(
            a.loc[:t, predictors(a)], b.loc[:t, predictors(b)]
        )
        self.assertFalse(
            {"target_return", "entry_price", "target_end", "exit_price"}
            & set(predictors(a))
        )

    def test_past_levels(self):
        b = bars(simulate_data(1), 5)
        f = feats(b)
        self.assertAlmostEqual(
            f.support_dist.iloc[21], b.close.iloc[21] / b.low.iloc[1:21].min() - 1
        )

    def test_gold_sessions(self):
        from features import session_days

        for start in ["2024-01-02 23:00Z", "2024-07-09 22:00Z"]:
            raw = simulate_data(1).iloc[:1380].copy()
            raw.index = pd.date_range(start, periods=1380, freq="min")
            b = session_days(raw, "XAUUSD")
            self.assertEqual(len(b), 1)
            self.assertEqual(b.index[0], raw.index[0] + pd.Timedelta(hours=23))
            self.assertTrue(session_days(raw.drop(raw.index[700]), "XAUUSD").empty)

    def test_duplicate_cannot_replace_missing_minute(self):
        raw = simulate_data(1)
        raw.index = raw.index.to_series().replace(raw.index[1], raw.index[0])
        with self.assertRaises(ValueError):
            bars(raw, 5)

"""Offline deterministic fixtures. No calendars, accounts or model training required."""

import datetime as dt
import math
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zoneinfo import ZoneInfo

import pandas as pd

from features import predictors, targets
from sentinel.bls import bulletin, numbers
from sentinel.collect import Context, ingest
from sentinel.db import Writer, connect, epoch, iso, local
from sentinel.features import sweep
from sentinel.fetch import Fetch
from sentinel.reactions import summary, window
from sentinel.server import payload, status


class Calendar(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.db = connect(self.root)
        self.addCleanup(self.db.close)
        self.t = epoch("2024-01-11T13:30:00+00:00")
        self.w = Writer(self.db, "fixture", "local", self.t + 864000)
        self.k = self.w.event("CPI", "Test", "2024-01-11")

    def test_timezone(self):
        self.assertEqual(local("2024-01-11", "08:30"), self.t)
        self.assertEqual(iso(local("2024-07-11", "08:30"))[11:16], "12:30")
        self.assertEqual(
            dt.datetime.fromtimestamp(self.t, ZoneInfo("Europe/Istanbul")).hour, 16
        )
        for day, hm in [("2024-03-10", "02:15"), ("2024-11-03", "01:30")]:
            with self.assertRaises(ValueError):
                local(day, hm)
        with self.assertRaises(ValueError):
            epoch("2024-01-11 08:30")

    def test_notice_release_revision(self):
        t = self.t
        self.w.notice(self.k, t, t - 600, forecast=3)
        self.w.release(self.k, t + 60, 4, anchor=t)
        self.w.revision(self.k, t + 86400, 9)
        before, pre, at, post, later = sweep(
            self.db, [t - 601, t - 60, t, t + 60, t + 86401]
        )
        self.assertTrue(math.isnan(before["s_until_min"]))
        self.assertEqual(pre["s_until_min"], 1)
        self.assertTrue(math.isnan(at["s_CPI_last"]))
        self.assertEqual(post["s_surprise"], 1)
        self.assertEqual(later["s_CPI_last"], 4)
        self.assertEqual(
            payload(self.db, self.root, {"at": t + 60})["past"][0]["revision"], None
        )
        self.assertEqual(
            payload(self.db, self.root, {"at": t + 86405})["past"][0]["revision"], 9
        )

    def test_reschedule(self):
        t = self.t
        self.w.notice(self.k, t, t - 300)
        self.w.notice(self.k, t + 120, t - 120)
        a, b = sweep(self.db, [t - 180, t - 60])
        self.assertEqual((a["s_until_min"], b["s_until_min"]), (3, 3))

    def test_missing_forecast_and_duplicates(self):
        t = self.t
        for _ in range(2):
            self.w.event("CPI", "Test", "2024-01-11")
            self.w.notice(self.k, t, t + 2, forecast=2)
            self.w.release(self.k, t + 60, 4, anchor=t)
        for table in ["events", "releases", "notices"]:
            self.assertEqual(
                self.db.execute(f"SELECT count(*) FROM {table}").fetchone()[0], 1
            )
        self.assertTrue(math.isnan(next(sweep(self.db, [t + 120]))["s_surprise"]))

    def test_standardization_past_only(self):
        for i, x in enumerate([1, 2, 3, 8]):
            key = self.w.event("X", "Test", "2024-01-11", key=str(i))
            self.w.notice(key, self.t + i, self.t - 60, forecast=0)
            self.w.release(key, self.t + i, x)
        self.assertEqual(next(sweep(self.db, [self.t + 3]))["s_surprise_z"], 6)

    def test_bls_edge_cases(self):
        self.assertIsNone(
            numbers(
                "cpi", "(CPI-U) rose 0.2 percent over the 2 months ending in November."
            )[0]
        )
        self.assertIsNone(
            numbers("empsit", "The unemployment rate for teenagers was 16.3 percent.")[
                1
            ]
        )
        self.assertIsNone(
            numbers(
                "cpi",
                "index for all items less food and energy decelerated. The index for all items less food and energy rose 1.9 percent.",
            )[1]
        )
        self.assertFalse(
            bulletin(
                self.w,
                "embargoed until 8:30 a.m. (ET) Friday, January 12, 2024",
                "cpi",
                "2024-01-11",
            )
        )

    def test_asof_yields_and_vol(self):
        t = self.t
        self.w.notice(self.k, t + 1800, t - 200)
        self.w.observation("DGS2", "2024-01-09", 4, "%", t)
        self.w.observation("DGS2", "2024-01-10", 4.2, "%", t + 1)
        pre, post = sweep(
            self.db,
            [t, t + 900],
            [{"time": t, "known": t, "kind": "CPI", "minutes": 15, "post": 7}],
        )
        for k in ["s_DGS2_bp", "s_prior_event_rms15"]:
            self.assertTrue(math.isnan(pre[k]))
        self.assertAlmostEqual(post["s_DGS2_bp"], 20)
        self.assertEqual(post["s_prior_event_rms15"], 7)

    def test_offline_resume(self):
        f = Fetch(self.root)
        url = "https://example.invalid/a"
        ctx = Context(self.db, f, "Mock", "2003-01-01", "2024-01-01")

        def parser(w, raw):
            w.event("X", raw, "2024-01-12")

        with patch("urllib.request.urlopen", side_effect=OSError), patch("time.sleep"):
            ctx.parse(url, parser)
        self.assertFalse(f.path(url).exists())
        self.assertFalse(self.db.execute("SELECT * FROM partitions").fetchall())
        with patch("urllib.request.urlopen") as get:
            response = get.return_value.__enter__.return_value
            response.length = 0
            response.read.return_value = b"Recovered"
            ctx.parse(url, parser)
            ctx.parse(url, parser)
            self.assertEqual(get.call_count, 1)
        self.assertEqual(Fetch(self.root, offline=True).get(url)[0], "Recovered")
        with self.assertRaises(FileNotFoundError):
            Fetch(self.root, offline=True).get(url + "b")
        f.prune(0, 0)
        self.assertFalse(f.path(url).exists())

    def test_stale(self):
        self.db.execute("INSERT INTO providers VALUES('A',10,10,'cached','')")
        self.assertTrue(status(self.db, 90000)[0]["stale"])
        self.w.release(self.k, self.t, 2)
        self.assertEqual(next(sweep(self.db, [self.t + 50 * 86400]))["s_stale_45d"], 1)

    def test_import_and_lookahead(self):
        ingest(
            self.w,
            [
                {
                    "id": 3,
                    "name": "Example",
                    "kind": "X",
                    "units": "%",
                    "importance": "high",
                    "country": "US",
                    "currency": "USD",
                    "scheduled": iso(self.t),
                    "published": iso(self.t),
                    "first": 4,
                }
            ],
        )
        self.assertTrue(math.isnan(next(sweep(self.db, [self.t]))["s_since_min"]))

    def test_reactions_and_gaps(self):
        index = pd.date_range("2024-01-11", periods=11, freq="min", tz="UTC")
        close = pd.Series([100] * 6 + [101, 102, 100, 99, 98], index=index)
        r = window(close, index[6], 5)
        self.assertAlmostEqual(r["move"], -200)
        self.assertTrue(r["reversed"])
        self.assertGreater(r["post"], r["pre"])
        self.assertIsNone(window(close.drop(index[7]), index[6], 5))
        self.assertEqual(
            summary([dict(**r, kind="Test", regime="Bullish", minutes=5)])[0][
                "interval"
            ],
            [None, None],
        )

    def test_existing_midas(self):
        index = pd.date_range("2024-01-11 13:15", periods=10, freq="15min", tz="UTC")
        df = pd.DataFrame({"open": range(1, 11), "t15_range": 1}, index=index)
        self.w.release(self.k, self.t + 60, 5)
        combined = df.join(
            pd.DataFrame(sweep(self.db, index.asi8 // 10**9), index=index)
        )
        self.assertEqual(predictors(combined), ["t15_range"])
        self.assertTrue(math.isnan(combined.s_CPI_last.iloc[1]))
        self.assertEqual(combined.s_CPI_last.iloc[2], 5)
        pd.testing.assert_frame_equal(
            targets(df, 15, 4, 1), targets(combined, 15, 4, 1)
        )


class Snapshot(unittest.TestCase):
    def test_real_seed_integrity_and_vintages(self):
        from sentinel.seed import restore

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            restore(root)
            restore(root)
            db = connect(root)
            try:
                self.assertEqual(
                    db.execute("pragma integrity_check").fetchone()[0], "ok"
                )
                self.assertEqual(list(db.execute("pragma foreign_key_check")), [])
                self.assertEqual(
                    db.execute("SELECT count(*) FROM observations").fetchone()[0], 24598
                )
                self.assertEqual(
                    db.execute("SELECT count(forecast) FROM notices").fetchone()[0], 0
                )
                self.assertEqual(
                    db.execute(
                        "SELECT actual FROM releases WHERE event='BLS/NFP/2024-01-05'"
                    ).fetchone()[0],
                    216000,
                )
                self.assertEqual(
                    [
                        row[0]
                        for row in db.execute(
                            "SELECT value FROM revisions WHERE event='BLS/NFP/2024-01-05' ORDER BY available"
                        )
                    ],
                    [333000, 290000],
                )
                self.assertIsNone(
                    db.execute(
                        "SELECT actual FROM releases WHERE event='BLS/UNRATE/2025-12-16'"
                    ).fetchone()[0]
                )
                a, b = sweep(
                    db, [local("2024-01-11", "08:30"), local("2024-01-11", "08:31")]
                )
                self.assertGreater(a["s_CPI_age_days"], 20)
                self.assertEqual(b["s_CPI_age_days"], 0)
                self.assertEqual(b["s_CPI_last"], 0.3)
                self.assertTrue(math.isnan(b["s_DGS10_bp"]))
                self.assertTrue(math.isnan(b["s_surprise"]))
            finally:
                db.close()

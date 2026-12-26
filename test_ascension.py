import unittest, tempfile, json
from pathlib import Path
from unittest.mock import patch
from urllib.error import HTTPError
import pandas as pd
import numpy as np
from ascension import select, validate, guards
from types import SimpleNamespace
from sentinel.guard import lease
from sentinel.collect import Context
from sentinel.fetch import Fetch
from sentinel.db import connect
from sentinel.server import payload
from history import fetch
from features import bars
from infer import Bundle
from study import cost, labels


class Ascension(unittest.TestCase):
    def test_collector(self):
        with tempfile.TemporaryDirectory() as t:
            root = Path(t)
            a = lease(root)
            with self.assertRaises(RuntimeError):
                lease(root)
            a.close()
            db = connect(root)
            f = Fetch(root)
            ctx = Context(db, f, "BLS", "2003", "2024")
            db.execute("insert into providers values('BLS',1,1,'cached','')")
            with patch(
                "urllib.request.urlopen",
                side_effect=HTTPError("x", 403, "no", {}, None),
            ):
                ctx.parse("https://example.invalid/file", None)
            self.assertIn("403", ctx.failures[0])
            self.assertTrue(payload(db, root, {})["sources"][0]["stale"])
            self.assertNotIn(
                "DFEDTAR", [v["series"] for v in payload(db, root, {})["trends"]]
            )
            db.close()

    def test_seal(self):
        with self.assertRaises(ValueError):
            fetch("BTCUSDT", "2025-01-01", "2026-02-01")

    def test_continuity(self):
        df = pd.DataFrame(
            index=pd.date_range("2024", periods=260, freq="15min").delete(110)
        )
        x = np.ones((259, 2))
        x[25] = np.nan
        b = select(df, x, [np.arange(len(x))], 4)[0]
        for i in [2, 25, 28, 110, 112]:
            self.assertNotIn(i, b)
        self.assertIn(113, b)

    def test_schema(self):
        b = Bundle.__new__(Bundle)
        b.meta = dict(features=["a"], seq=2, schema="X")
        for args in [
            (["b"], [0, 900], "X"),
            (["a"], [0, 900], "Y"),
            (["a"], [0, 901], "X"),
        ]:
            with self.assertRaises(ValueError):
                b.named(args[0], [], args[1], args[2])

    def test_settings(self):
        c = json.loads(Path("ascension.json").read_text())
        for n, w, p in c["sizes"].values():
            validate(dict(c, rounds=n, ORACLE=w, PROPHET=p))
        with self.assertRaises(ValueError):
            validate(dict(c, rounds=3, ORACLE=1, PROPHET=17))
        self.assertEqual(
            guards(
                SimpleNamespace(rate=2.0, minutes=90, budget=10, spent=9, cpu=False)
            ),
            30,
        )

    def test_costs(self):
        c = {"costs_bps": {"a": {"fee": 10, "finance": 2}}}
        self.assertEqual(
            labels(
                pd.DataFrame({"target_return": [0.001, 0.002]}), cost(c, "a")
            ).tolist(),
            [1, 2],
        )

    def test_bars(self):
        df = pd.DataFrame(
            1.0,
            index=pd.date_range("2024", periods=1441, freq="min", tz="UTC"),
            columns=["open", "high", "low", "close", "volume"],
        )
        for tf in (1, 5, 15, 30, 60, 240, 1440):
            df.iloc[tf:, 0:4] = 2
            self.assertEqual(bars(df, tf).iloc[0].close, 1)
            df.iloc[:, :] = 1

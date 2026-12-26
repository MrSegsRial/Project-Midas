"""Run once per symbol. Rechecking existing monthly hashes makes retries safe."""

import argparse
from pathlib import Path
import pandas as pd
from market import EARLIEST, months, download, utc, checked, write_json


def missing_session(asset, index, a, b):
    expected = pd.date_range(str(a), str(b), freq="min", inclusive="left", tz="UTC")
    if asset in ("EURUSD", "XAUUSD"):
        ny = expected.tz_convert("America/New_York")
        hour = ny.hour
        dow = ny.weekday
        expected = expected[
            ((dow < 5) & (hour < 17))
            | (((dow < 4) | (dow == 6)) & (hour >= (18 if asset == "XAUUSD" else 17)))
        ]
    return len(expected.difference(index))


def fetch(asset, start, end):
    lo = max(utc(start), utc(EARLIEST[asset]))
    hi = utc(end)
    if (
        hi > utc("2026-01-01")
        or lo >= hi
        or hi.day != 1
        or hi != hi.normalize()
        or (lo.day != 1 and lo != utc(EARLIEST[asset]))
    ):
        raise ValueError("use month boundaries through 2026-01-01 exclusive")
    report = {}
    for m in reversed(list(months(str(lo.date()), end))):
        a, b = max(lo, m).date(), (m + pd.offsets.MonthBegin()).date()
        download(asset, str(a), str(b))
        p = Path(f"data/raw/{asset}/{a}_{b}.parquet")
        report[str(a)] = checked(p)
        idx = pd.read_parquet(p, columns=["close"]).index
        if idx.has_duplicates or not idx.is_monotonic_increasing:
            raise ValueError("duplicate/unordered")
        report[str(a)]["missing_in_expected_session"] = missing_session(
            asset, idx, a, b
        )
        write_json(report, Path(f"runs/history/{asset}-{lo.date()}-{hi.date()}.json"))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("asset", choices=EARLIEST)
    p.add_argument("--start", default="2003-01-01")
    p.add_argument("--end", default="2026-01-01")
    a = p.parse_args()
    fetch(a.asset, a.start, a.end)

"""Investigate gold H1 discrepancies using contemporaneous bid ticks, never used for fitting."""

import os
import shutil
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

from features import bars
from market import checked, digest, write_parquet

COLUMNS = ["open", "high", "low", "close"]


def fetch(t):
    p = Path("data/tick_checks") / f"{t:%Y-%m-%dT%H}.parquet"
    if not p.exists():
        with tempfile.TemporaryDirectory() as tmp:
            exe = shutil.which("npx.cmd" if os.name == "nt" else "npx")
            subprocess.run(
                [
                    exe,
                    "--yes",
                    "dukascopy-node@1.52.0",
                    "-i",
                    "xauusd",
                    "-from",
                    t.strftime("%Y-%m-%dT%H:00:00Z"),
                    "-to",
                    (t + pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:00:00Z"),
                    "-t",
                    "tick",
                    "-f",
                    "csv",
                    "--directory",
                    tmp,
                    "--batch-size",
                    "1",
                    "--waf-mode",
                    "off",
                    "--rate-limit-retries",
                    "0",
                    "--no-waf-token-cache",
                ],
                env={**os.environ, "NODE_USE_ENV_PROXY": "1"},
                check=True,
                timeout=90,
                stdout=subprocess.DEVNULL,
            )
            files = list(Path(tmp).glob("*.csv"))
            if len(files) != 1:
                raise ValueError("No unique tick file")
            ticks = pd.read_csv(files[0])
            ticks.index = pd.to_datetime(ticks.pop("timestamp"), unit="ms", utc=True)
            if (
                ticks.empty
                or not ticks.index.is_monotonic_increasing
                or ticks.index.min() < t
                or ticks.index.max() >= t + pd.Timedelta(hours=1)
            ):
                raise ValueError("Invalid tick window")
            if not np.isfinite(ticks).all().all() or (ticks.bidPrice <= 0).any():
                raise ValueError("Invalid prices")
            write_parquet(ticks, p)
    return pd.read_parquet(p), digest(p)


def audit():
    base = Path("data/hourly/XAUUSD")
    records = []
    for ref in sorted(base.glob("*.parquet")):
        checked(ref)
        hourly = pd.read_parquet(ref)
        minute_path = next(Path("data/raw/XAUUSD").glob(ref.stem + "-01_*.parquet"))
        checked(minute_path)
        minute = pd.read_parquet(minute_path)
        agg = bars(minute, 60)
        agg.index -= pd.Timedelta(hours=1)
        diff = (agg[COLUMNS] - hourly[COLUMNS]).abs().max(axis=1)
        for t in diff.index[diff > 1e-7]:
            ticks, sha = fetch(t)
            tick_hours = ticks.bidPrice.resample("h").ohlc().iloc[0]
            mt = ticks.bidPrice.resample("min").ohlc()
            m = minute.loc[t : t + pd.Timedelta(minutes=59), COLUMNS]
            bad = (mt.reindex(m.index) - m).abs().max(axis=1).fillna(np.inf) > 1e-7
            record = {
                "hour": t,
                "ticks": len(ticks),
                "minute_errors": int(bad.sum()),
                "minute_vs_ticks": float(
                    (agg.loc[t, COLUMNS] - tick_hours).abs().max()
                ),
                "hourly_vs_ticks": float(
                    (hourly.loc[t, COLUMNS] - tick_hours).abs().max()
                ),
                "mismatched_fields": ",".join(
                    k for k in COLUMNS if abs(agg.at[t, k] - hourly.at[t, k]) > 1e-7
                ),
                "sha256": sha,
            }
            records.append(record)
            print(
                len(records),
                t,
                record["minute_errors"],
                record["minute_vs_ticks"],
                record["hourly_vs_ticks"],
                flush=True,
            )
            pd.DataFrame(records).to_csv(base / "tick_audit.csv", index=False)


if __name__ == "__main__":
    audit()

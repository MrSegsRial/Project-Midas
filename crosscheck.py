"""Check strict hourly OHLC aggregations against each provider's separately published H1 feed."""

import sys
from pathlib import Path

import pandas as pd

from features import bars
from market import (
    binance,
    checked,
    digest,
    dukascopy,
    months,
    write_json,
    write_parquet,
)
from study import config


def crosscheck(symbol):
    c = config()
    start, end = c["start"], c["boundaries"][-1]
    base = Path("data/hourly") / symbol
    base.mkdir(exist_ok=True, parents=True)
    rows = []
    for m in months(start, end):
        next_month = m + pd.offsets.MonthBegin()
        hourly = base / f"{m:%Y-%m}.parquet"
        if not hourly.exists() or not hourly.with_suffix(".json").exists():
            if symbol == "BTCUSDT":
                reference, source = binance(symbol, m, interval="1h")
            else:
                reference, source = dukascopy(symbol, m, next_month, interval="h1")
            reference = reference.loc[
                (reference.index >= m) & (reference.index < next_month)
            ]
            if (
                reference.empty
                or not (reference.index == reference.index.floor("h")).all()
            ):
                raise ValueError("Invalid hourly timestamps")
            write_parquet(reference, hourly)
            write_json(
                {"parquet_sha256": digest(hourly), "source": source},
                hourly.with_suffix(".json"),
            )
        checked(hourly)
        ref = pd.read_parquet(hourly)
        p = Path("data/raw") / symbol / f"{m:%Y-%m-%d}_{next_month:%Y-%m-%d}.parquet"
        checked(p)
        agg = bars(pd.read_parquet(p), 60)
        agg.index -= pd.Timedelta(hours=1)
        overlap = agg.index.intersection(ref.index)
        if not len(overlap):
            raise ValueError("No shared timestamp")
        keys = ["open", "high", "low", "close"]
        delta = (agg.loc[overlap, keys] - ref.loc[overlap, keys]).abs().max(axis=1)
        rows.append(
            {
                "month": m.strftime("%Y-%m"),
                "provider_hours": len(ref),
                "complete_hours": len(agg),
                "overlap": len(overlap),
                "different_ohlc": int((delta > 1e-7).sum()),
                "max_abs_diff": delta.max(),
            }
        )
        print(symbol, rows[-1], flush=True)
        pd.DataFrame(rows).to_csv(base / "comparison.csv", index=False)


if __name__ == "__main__":
    for token in sys.argv[1:] or ["XAUUSD", "BTCUSDT"]:
        crosscheck(token)

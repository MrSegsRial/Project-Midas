"""Incremental optional development feeds. Use documented first availability only."""

from pathlib import Path
import argparse
import pandas as pd
import numpy as np
from features import bars
from market import partitions, ASSETS, atomic
from atlas import validate

NAMES = sorted(
    set(ASSETS)
    | {
        "XAGUSD",
        "DXY",
        "WTI",
        "SPY",
        "QQQ",
        "VIX",
        "DGS2",
        "DGS10",
        "BTC_FUNDING",
        "BTC_OI",
    }
)


def update(name, source=None, start="2024-01-01"):
    if name not in NAMES:
        raise ValueError("feed")
    dest = Path("runs/feeds") / (name + ".csv")
    old = pd.Series(dtype=float)
    if dest.exists():
        d = pd.read_csv(dest, float_precision="round_trip")
        old = pd.Series(
            d.value.to_numpy(), index=pd.to_datetime(d.available_utc, utc=True)
        )

    def save(new):
        nonlocal old
        validate(new)
        if not np.isfinite(new).all() or new.index.max().year >= 2026:
            raise ValueError("invalid values or period")
        common = new.index.intersection(old.index)
        if len(common) and not np.array_equal(old.loc[common], new.loc[common]):
            raise ValueError("conflicting observation, preserve the vintage")
        old = (
            pd.concat([old, new[~new.index.isin(old.index)]]).sort_index()
            if len(old)
            else new
        )
        atomic(
            dest,
            lambda p: (
                old.rename("value")
                .rename_axis("available_utc")
                .to_csv(p, date_format="%Y-%m-%dT%H:%M:%SZ")
            ),
        )

    if source:
        d = pd.read_csv(source)
        if (
            list(d) != ["available_utc", "value"]
            or not d.available_utc.str.fullmatch(
                r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ"
            ).all()
        ):
            raise ValueError("availability UTC required")
        save(
            pd.Series(
                d.value.to_numpy(float), index=pd.to_datetime(d.available_utc, utc=True)
            )
        )
    elif name in ASSETS:
        for _, m in partitions(name, start, "2026-01-01"):
            bar = bars(m, 15)
            close = bar.close[bar.index.year < 2026]
            if len(close):
                save(close)
    else:
        raise ValueError("supply an authorized point-in-time CSV")
    print(dest, len(old), "rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("name", choices=NAMES)
    p.add_argument("--csv", type=Path)
    p.add_argument("--start", default="2024-01-01")
    a = p.parse_args()
    update(a.name, a.csv, a.start)

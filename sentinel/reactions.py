"""Descriptive event studies. Never use end-of-study aggregates in feature joins."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

from market import digest, partitions, write_json

HORIZONS = (1, 5, 15, 30, 60, 240, 1440)
START = "2024-01-01"
STOP = "2026-01-01"


def window(close, at, h):
    """Minute-open index. Require h full returns before and after release."""
    start = at - pd.Timedelta(minutes=h + 1)
    end = at + pd.Timedelta(minutes=h - 1)
    values = close.loc[start:end].to_numpy(dtype=float)
    if len(values) != 2 * h + 1 or not np.isfinite(values).all() or values.min() <= 0:
        return None
    returns = np.diff(np.log(values)) * 10000
    rms = lambda x: float(np.sqrt(np.mean(x * x)))
    move = float((values[-1] / values[h] - 1) * 10000)
    first = float(values[h + 1] - values[h])
    return {
        "move": move,
        "pre": rms(returns[:h]),
        "post": rms(returns[h:]),
        "reversed": None if h == 1 or first == 0 else bool(first * move < 0),
    }


def summary(rows):
    result = []
    groups = defaultdict(list)
    for r in rows:
        for regime in {"All", r["regime"]}:
            groups[r["kind"], regime, r["minutes"]].append(r)
    for (kind, regime, h), batch in sorted(groups.items()):
        moves = np.array([r["move"] for r in batch])
        n = len(moves)
        rev = [r["reversed"] for r in batch if r["reversed"] is not None]
        interval = [None, None]
        if n >= 5:
            sample = np.random.default_rng(42).choice(moves, (1000, n))
            interval = np.quantile(np.median(sample, axis=1), [0.025, 0.975]).tolist()
        result.append(
            {
                "kind": kind,
                "regime": regime,
                "minutes": h,
                "n": n,
                "median": float(np.median(moves)),
                "interval": interval,
                "up": int((moves > 0).sum()),
                "down": int((moves < 0).sum()),
                "flat": int((moves == 0).sum()),
                "delta": float(np.median([r["post"] - r["pre"] for r in batch])),
                "reversal": sum(rev) / len(rev) if rev else None,
                "rev_n": len(rev),
            }
        )
    return result


def months(asset):
    """Overlap adjacent partitions without concatenating years of minutes."""
    prev = pd.Series(dtype=float, index=pd.DatetimeIndex([], tz="UTC"))
    date = current = None
    for month, bars in partitions(asset, START, STOP):
        nxt = bars.close
        if current is not None:
            yield date, pd.concat([prev, current, nxt.head(1440)])
            prev = current.tail(1441)
        date, current = month, nxt
    if current is not None:
        yield date, pd.concat([prev, current])


def analyze(db, root, asset):
    frame = Path("snapshots/walk") / asset / "frame.parquet"
    regime = (
        pd.read_parquet(frame, columns=["regime"]).regime if frame.exists() else None
    )
    events = db.execute("""SELECT DISTINCT kind,anchor,available FROM events JOIN releases ON event=id
        WHERE anchor IS NOT NULL AND anchor%60=0 AND kind NOT IN ('CORE_CPI','CORE_PCE','UNRATE')
        ORDER BY anchor""")
    event_list = [
        (kind, pd.Timestamp(t, unit="s", tz="UTC"), at) for kind, t, at in events
    ]
    rows = []
    for month, close in months(asset):
        if (
            not close.index.is_monotonic_increasing
            or close.index.has_duplicates
            or (close.index.second != 0).any()
        ):
            raise ValueError("invalid minute data")
        for kind, t, available in event_list:
            if not month <= t < month + pd.offsets.MonthBegin():
                continue
            label = regime.get(t.floor("15min")) if regime is not None else None
            for h in HORIZONS:
                result = window(close, t, h)
                if result:
                    stamp = int(t.timestamp())
                    rows.append(
                        dict(
                            kind=kind,
                            time=stamp,
                            known=max(available, stamp + 60 * h),
                            minutes=h,
                            regime=label if pd.notna(label) else "Unclassified",
                            **result,
                        )
                    )
    data = {
        "asset": asset,
        "from_utc": START,
        "until_utc": STOP,
        "partitions": {
            p.name: digest(p)
            for p in sorted((Path("data/raw") / asset).glob("*.parquet"))
            if START <= p.name[:10] < STOP
        },
        "events": rows,
        "groups": summary(rows),
    }
    write_json(data, Path(root) / f"{asset}.json")
    print(asset, len(rows), "complete event windows")
    return rows


def history(root, asset):
    path = Path(root) / f"{asset}.json"
    return json.loads(path.read_text())["events"] if path.exists() else []

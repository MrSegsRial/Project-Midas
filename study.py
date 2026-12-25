"""Validated snapshots, prediction-time features and purged expanding windows."""

import hashlib
import itertools
import json
from pathlib import Path

import numpy as np
import pandas as pd

from features import aligned, bars, feats, predictors, sessions, targets
from market import (
    ROOT,
    checked,
    digest,
    months,
    utc,
    verify_index,
    write_json,
    write_parquet,
)

NAMES = ["SCOUT", "ORACLE", "PROPHET", "MIDAS"]
REGIMES = ["Bullish", "Bearish", "Sideways", "High volatility"]


def config(path="experiment.json"):
    c = json.loads(Path(path).read_text())
    if (
        not c["assets"]
        or len(set(c["assets"])) != len(c["assets"])
        or len(c["trial"]) != 2
        or len(c["boundaries"]) < 2
    ):
        raise ValueError(
            "Choose unique markets, two trial dates and at least two test boundaries"
        )
    if not c["name"] or Path(c["name"]).name != c["name"] or c["name"] in {".", ".."}:
        raise ValueError("Use one folder name for the experiment")
    if len(c["frames"]) != len(set(c["frames"])):
        raise ValueError("Duplicate timeframe")
    if (
        any(not np.isfinite(c[k]) or c[k] <= 0 for k in ["lr", "tree_lr", "stack_C"])
        or not 0 <= c["weight_decay"] < 1
    ):
        raise ValueError("Invalid optimization settings")
    if not set(c["assets"]) <= {"XAUUSD", "BTCUSDT"}:
        raise ValueError("Unknown asset")
    if any(
        c[k] < 1
        for k in [
            "seq",
            "delay",
            "horizon",
            "epochs",
            "patience",
            "batch",
            "rounds",
            "depth",
            "width",
            "compare_width",
        ]
    ):
        raise ValueError("Check training and timing parameters")
    if any(c[k] % 4 for k in ["width", "compare_width"]):
        raise ValueError("Attention needs widths divisible by four")
    if not (0 < c["confidence"] <= 1) or any(
        v < 0 or not np.isfinite(v)
        for a in c["assets"]
        for v in c["costs_bps"][a].values()
    ):
        raise ValueError("Invalid cutoff or costs")
    bounds = [utc(t) for t in [c["start"], *c["trial"], *c["boundaries"]]]
    if (
        any(t.day != 1 or t != t.normalize() for t in bounds)
        or any(b <= a for a, b in itertools.pairwise(bounds))
        or bounds[1] < utc("2024-04-01")
    ):
        raise ValueError("Use increasing UTC month starts and keep v0.2 test separate")
    if c["base"] not in c["frames"] or any(
        tf not in [5, 15, 30, 60, 240] or tf % c["base"] for tf in c["frames"]
    ):
        raise ValueError("Unsupported frame")
    return c


def signature(obj):
    return hashlib.sha256(
        json.dumps(obj, sort_keys=True, allow_nan=False).encode()
    ).hexdigest()


def cost(c, asset):
    return sum(c["costs_bps"][asset].values()) / 10000


def inspect_part(asset, month, p):
    info = checked(p)
    end = month + pd.offsets.MonthBegin()
    if utc(info["start"]) != month or utc(info["end"]) != end:
        raise ValueError(f"Wrong dates {p}")
    raw = pd.read_parquet(p)
    if (
        not raw.index.is_monotonic_increasing
        or raw.index.has_duplicates
        or str(raw.index.tz) != "UTC"
    ):
        raise ValueError(f"Unordered, duplicated or non-UTC index in {p}")
    # Round-trip through the original OHLCV validator.
    raw = verify_index(raw)
    if (
        len(raw) != info["rows"]
        or raw.empty
        or raw.index[0] < month
        or raw.index[-1] >= end
    ):
        raise ValueError(f"Outside {p}")
    grid = pd.date_range(month, end, freq="min", inclusive="left")
    if asset == "BTCUSDT":
        if not raw.index.equals(grid) or raw.volume.isna().any():
            raise ValueError(f"Incomplete Binance month {month}")
        expected = grid
    else:
        local = grid.tz_convert("America/New_York")
        w, h = local.weekday, local.hour
        expected = grid[((w < 5) & (h < 17)) | (((w < 4) | (w == 6)) & (h >= 18))]
    # Expected minutes are a diagnostic only. Never replace absent observations.
    missing = expected.difference(raw.index)
    if len(missing) > 0.12 * len(expected):
        raise ValueError(f"Investigate coverage in {p}")
    date_gaps = missing.normalize().value_counts().sort_values(ascending=False)
    return raw, {
        "month": str(month.date()),
        "rows": len(raw),
        "expected": len(expected),
        "missing_in_session": len(missing),
        "outside_session": len(raw.index.difference(expected)),
        "first": str(raw.index.min()),
        "last": str(raw.index.max()),
        "largest_missing_days": {
            str(k.date()): int(v) for k, v in date_gaps.head(5).items()
        },
        "source": info["source"],
        "sha256": info["parquet_sha256"],
    }


def regimes(b, base):
    # Trailing twelve trading hours. A high-volatility bar takes precedence.
    n = 12 * 60 // base
    r = np.log(b.close).diff()
    rv = (r.pow(2).rolling(n).sum()).pow(0.5)
    trend = r.rolling(n).sum() / rv.replace(0, np.nan)
    cutoff = rv.shift(1).rolling(n * 40, min_periods=n * 10).quantile(0.75)
    return pd.Series(
        np.select(
            [rv > cutoff, trend > 1, trend < -1],
            [REGIMES[3], REGIMES[0], REGIMES[1]],
            default=REGIMES[2],
        ),
        index=b.index,
    ).where(cutoff.notna())


def make_frame(c, asset, candles):
    base = c["base"]
    b = candles[base]
    pieces = [b, sessions(b.index)]
    for tf in c["frames"]:
        f = (
            feats(candles[tf], asset == "BTCUSDT")
            .astype("float32")
            .add_prefix(f"t{tf}_")
        )
        pieces.append(aligned(f, b.index, tf))
    df = pd.concat(pieces, axis=1).replace([np.inf, -np.inf], np.nan)
    df["regime"] = regimes(b, base)
    # Preserve full causal feature history, including rows without a usable future label.
    fcols = predictors(df)
    ok = df[fcols].notna().all(axis=1)
    seq = c["seq"]
    contiguous = b.index.to_series().diff(seq - 1) == pd.Timedelta(
        minutes=base * (seq - 1)
    )
    df["ready"] = (ok.rolling(seq).sum() == seq) & contiguous & df.regime.notna()
    return df.join(targets(b, base, c["horizon"], c["delay"]))


def prepare(c, asset, end, out):
    out.mkdir(parents=True, exist_ok=True)
    parts = []
    tables = {tf: [] for tf in c["frames"]}
    minute = []
    for m in months(c["start"], end):
        p = (
            ROOT
            / "raw"
            / asset
            / f"{m:%Y-%m-%d}_{m + pd.offsets.MonthBegin():%Y-%m-%d}.parquet"
        )
        raw, info = inspect_part(asset, m, p)
        parts.append(info)
        for tf, parts_for_frame in tables.items():
            parts_for_frame.append(bars(raw, tf))
        minute.append(raw[["open", "high", "low"]])
    df = make_frame(c, asset, {k: pd.concat(v) for k, v in tables.items()})
    paths = pd.concat(minute)
    write_parquet(df, out / "frame.parquet")
    write_parquet(paths, out / "minute.parquet")
    meta = {
        "asset": asset,
        "rows": len(paths),
        "bars": len(df),
        "eligible": int((df.ready & df.target_end.notna()).sum()),
        "features": predictors(df),
        "parts": parts,
        "config": signature(c),
        "end": end,
        "frame_sha256": digest(out / "frame.parquet"),
        "minute_sha256": digest(out / "minute.parquet"),
    }
    write_json(meta, out / "manifest.json")
    print(
        asset,
        meta["rows"],
        "minutes,",
        meta["eligible"],
        "eligible decisions,",
        len(meta["features"]),
        "features",
    )
    return meta


def load(c, asset, end, out):
    meta = json.loads((out / "manifest.json").read_text())
    if (meta["config"], meta["asset"], meta["end"]) != (signature(c), asset, end):
        raise ValueError("Rebuild this snapshot with prepare")
    for key in ["frame", "minute"]:
        if digest(out / f"{key}.parquet") != meta[f"{key}_sha256"]:
            raise ValueError("Snapshot digest mismatch")
    return (
        pd.read_parquet(out / "frame.parquet"),
        pd.read_parquet(out / "minute.parquet"),
        meta,
    )


def split(df, left, right):
    start, stop = utc(left), utc(right)
    boundaries = (
        [df.index.min()]
        + [start - pd.DateOffset(months=i) for i in (3, 2, 1, 0)]
        + [stop]
    )
    if any(b <= a for a, b in itertools.pairwise(boundaries)):
        raise ValueError("Not enough history")
    blocks = []
    for lo, hi in itertools.pairwise(boundaries):
        ix = np.flatnonzero(
            df.ready & (df.index >= lo) & (df.index < hi) & (df.target_end < hi)
        )
        if len(ix) < 100:
            raise ValueError(f"Only {len(ix)} rows in {lo} to {hi}")
        blocks.append(ix)
    return blocks


def labels(df, fee):
    return np.select(
        [df.target_return < -fee, df.target_return > fee], [0, 2], default=1
    ).astype(np.int64)

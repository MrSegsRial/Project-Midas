"""Build an alternate training dataset from available pre-holdout partitions."""

from pathlib import Path
import argparse, shutil
import pandas as pd
import numpy as np
from market import partitions, write_json, write_parquet, digest, ASSETS, CRYPTO
from features import bars, session_days, feats, aligned, predictors, sessions
from study import regimes
from sentinel.db import connect
from sentinel.dataset import prepare
from sentinel.seed import restore


def build(asset, start, frames, base=15):
    if (
        base not in (1, 5, 15, 30, 60, 240)
        or base not in frames
        or not set(frames) <= set([1, 5, 15, 30, 60, 240, 1440])
    ):
        raise ValueError("frames")
    root = Path("runs/expanded" if base == 15 else f"runs/expanded-{base}")
    snap = root / "snapshots" / asset
    snap.mkdir(parents=True, exist_ok=True)
    parts = []
    minutes = []
    tail = None
    for month, m in partitions(asset, start, "2026-01-01"):
        if m.empty:
            continue
        minutes.append(m[["open", "high", "low"]])
        history = pd.concat([tail, m]) if tail is not None else m
        b = bars(m, base)
        chunk = [b, sessions(b.index)]
        for tf in frames:
            candle = (
                session_days(history, asset)
                if tf == 1440 and asset not in CRYPTO
                else bars(history.loc[month - pd.Timedelta(minutes=405 * tf) :], tf)
            )
            # Bound short-frame warmup, retain enough history for the daily EMA.
            if tf < 1440:
                candle = candle.loc[month - pd.Timedelta(minutes=400 * tf) :]
            signals = (
                feats(candle, asset in CRYPTO).astype("float32").add_prefix(f"t{tf}_")
            )
            chunk.append(aligned(signals, b.index, tf))
        parts.append(pd.concat(chunk, axis=1))
        tail = history.loc[month - pd.Timedelta(days=360) :]
    if not parts:
        raise ValueError("no history")
    df = pd.concat(parts).replace([np.inf, -np.inf], np.nan)
    df["regime"] = regimes(df, base)
    names = predictors(df)
    ok = df[names].notna().all(axis=1)
    df["ready"] = (
        (ok.rolling(8).sum() == 8)
        & df.regime.notna()
        & (df.index.to_series().diff(7) == pd.Timedelta(minutes=7 * base))
    )
    if not df.ready.any():
        raise ValueError("No eligible windows. Check history and strict daily coverage")
    write_parquet(df, snap / "frame.parquet")
    write_parquet(pd.concat(minutes), snap / "minute.parquet")
    write_json(
        dict(
            features=names,
            base_minutes=base,
            start=start,
            end="2026-01-01",
            frame_sha256=digest(snap / "frame.parquet"),
            minute_sha256=digest(snap / "minute.parquet"),
        ),
        snap / "manifest.json",
    )
    source = Path("runs/sentinel")
    restore(source)
    report = source / (asset + ".json")
    if report.exists():
        shutil.copyfile(report, root / report.name)
    db = connect(source)
    db.execute("BEGIN")
    prepare(
        db,
        root,
        asset,
        base=snap,
        horizons=[k // base for k in (15, 60, 240, 1440) if k % base == 0],
    )
    db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("asset", choices=ASSETS)
    p.add_argument("--start", default="2003-01-01")
    p.add_argument("--frames", nargs="+", type=int, default=[15, 60, 240])
    p.add_argument("--base", type=int, default=15)
    args = p.parse_args()
    build(args.asset, args.start, args.frames, args.base)

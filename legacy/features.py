"""Features are indexed by the first time each bar is fully observable."""

import numpy as np
import pandas as pd

from market import CRYPTO, ROOT, digest, partitions, write_json, write_parquet

TIMEFRAMES = (5, 15, 30, 60, 240, 1440)


def bars(df, n):
    # Index means candle CLOSE (availability), not the opening time.
    if df.index.has_duplicates or not df.index.is_monotonic_increasing:
        raise ValueError("Resampling requires ordered unique minutes")
    rs = df.resample(f"{n}min", label="right", closed="left", origin="epoch")
    o = rs.agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    # Reject any interval with missing minutes. Do not fabricate weekend candles.
    o = o[rs.close.count() == n]
    o["volume"] = o.volume.where(rs.volume.count() == n)
    return o


def session_days(raw, asset):
    """Strict NY close convention, 18-17 for gold, 17-17 for EUR. No partial days."""
    local = raw.index.tz_convert("America/New_York").tz_localize(None)
    day = local.normalize() + pd.to_timedelta((local.hour >= 17).astype(int), unit="D")
    close = (
        (day + pd.Timedelta(hours=17)).tz_localize("America/New_York").tz_convert("UTC")
    )
    keep = day.weekday < 5
    if asset == "XAUUSD":
        keep &= local.hour != 17
    expected = 1380 if asset == "XAUUSD" else 1440
    g = raw.loc[keep].groupby(close[keep])
    result = g.agg(
        {"open": "first", "high": "max", "low": "min", "close": "last", "volume": "sum"}
    )
    result["volume"] = result.volume.where(g.volume.count() == expected)
    return result.loc[g.close.count() == expected].rename_axis("time")


def feats(b, volume=True):
    c = b.close
    r = np.log(c).diff()
    atr = pd.concat(
        [b.high - b.low, (b.high - c.shift()).abs(), (b.low - c.shift()).abs()], axis=1
    ).max(axis=1)
    up = c.diff().clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    dn = (
        (-c.diff()).clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    )
    rsi = 100 * up / (up + dn).replace(0, np.nan)
    m = (
        c.ewm(span=12, adjust=False, min_periods=12).mean()
        - c.ewm(span=26, adjust=False, min_periods=26).mean()
    )
    f = pd.DataFrame(index=b.index)
    f["ret"] = r
    f["range"] = (b.high - b.low) / c
    f["body"] = (c - b.open) / b.open
    f["atr14"] = atr.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean() / c
    f["rsi14"] = rsi
    f["macd"] = m / c
    f["macd_hist"] = (m - m.ewm(span=9, adjust=False, min_periods=9).mean()) / c
    for k in (9, 20, 50, 200):
        f[f"ema{k}"] = c / c.ewm(span=k, adjust=False, min_periods=k).mean() - 1
    for k in (5, 20, 50):
        f[f"vol{k}"] = r.rolling(k).std()
    f["bb_z"] = (c - c.rolling(20).mean()) / c.rolling(20).std().replace(0, np.nan)
    # Volume is only relative to its own feed; for absent volume omit the feature.
    if volume:
        vol = np.log1p(b.volume)
        f["volume_rel"] = vol - vol.rolling(20).mean()
        typical = (b.high + b.low + c) / 3
        vwap = (typical * b.volume).rolling(20).sum() / b.volume.rolling(
            20
        ).sum().replace(0, np.nan)
        f["vwap20_dist"] = c / vwap - 1
    f["sma20"] = c / c.rolling(20).mean() - 1
    f["roc10"] = c / c.shift(10) - 1
    lo, hi = rsi.rolling(14).min(), rsi.rolling(14).max()
    f["stoch_rsi"] = (rsi - lo) / (hi - lo).replace(0, np.nan)
    f.loc[hi == lo, "stoch_rsi"] = 0.5

    def smooth(s):
        return s.ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()

    u, d = b.high.diff(), -b.low.diff()
    plus = smooth(u.where((u > d) & (u > 0), 0))
    minus = smooth(d.where((d > u) & (d > 0), 0))
    dx = (plus - minus).abs() / (plus + minus).replace(0, np.nan)
    f["adx14"] = 100 * smooth(dx.where(plus + minus != 0, 0))
    f["bb_width"] = 4 * c.rolling(20).std() / c.rolling(20).mean()
    f["vol_ratio"] = f.vol20 / f.vol20.rolling(100).median().replace(0, np.nan)
    f["upper_wick"] = (b.high - np.maximum(c, b.open)) / c
    f["lower_wick"] = (np.minimum(c, b.open) - b.low) / c
    support = b.low.shift().rolling(20).min()
    resistance = b.high.shift().rolling(20).max()
    f["support_dist"] = c / support - 1
    f["resistance_dist"] = c / resistance - 1
    f["break_up"] = c > resistance
    f["break_down"] = c < support
    f["false_up"] = (b.high > resistance) & (c <= resistance)
    f["false_down"] = (b.low < support) & (c >= support)
    f["trend"] = np.sign(f.ema50 - f.ema9) * (f.adx14 >= 25)
    f["consolidation"] = (f.adx14 < 20) & (f.vol_ratio < 1)
    # Confirm a 5-bar pivot two bars after its occurrence, never backdate it.
    for kind, series, level in (
        ("high", b.high, b.high.rolling(5).max()),
        ("low", b.low, b.low.rolling(5).min()),
    ):
        pivot = series.shift(2).where(series.shift(2) == level)
        prev = pivot.ffill().shift()
        f["swing_" + kind] = pivot.notna()
        f["higher_" + kind] = pivot > prev
        f["lower_" + kind] = pivot < prev
    return f


def simulate_data(days=240):
    # Explicitly synthetic: tests plumbing only; no market claim.
    rng = np.random.default_rng(42)
    n = days * 1440
    t = pd.date_range("2020-01-01", periods=n, freq="min", tz="UTC")
    c = 100 * np.exp(np.cumsum(rng.normal(0, 0.001, n)))
    o = np.r_[c[0], c[:-1]]
    return pd.DataFrame(
        {
            "open": o,
            "high": np.maximum(o, c) * 1.0003,
            "low": np.minimum(o, c) * 0.9997,
            "close": c,
            "volume": rng.lognormal(1, 1, n),
        },
        index=t.rename("time"),
    )


def aligned(f, index, minutes):
    # Exact expiry when the next close is due, even when that close is missing.
    return f.reindex(
        index,
        method="ffill",
        tolerance=pd.Timedelta(minutes=minutes) - pd.Timedelta(seconds=1),
    )


def predictors(df):
    return [
        c
        for c in df
        if c.startswith(tuple(f"t{k}_" for k in TIMEFRAMES) + ("hour_", "session_"))
    ]


def sessions(index):
    out = pd.DataFrame(index=index)
    h = index.hour + index.minute / 60
    out["hour_sin"] = np.sin(2 * np.pi * h / 24)
    out["hour_cos"] = np.cos(2 * np.pi * h / 24)
    for key, zone in [
        ("ny", "America/New_York"),
        ("london", "Europe/London"),
        ("tokyo", "Asia/Tokyo"),
    ]:
        local = index.tz_convert(zone)
        out["session_" + key] = (
            (local.weekday < 5) & (local.hour >= 8) & (local.hour < 17)
        ).astype(int)
    return out


def targets(b, base, horizon, delay):
    if base < 1 or horizon < 1 or delay < 1:
        raise ValueError("Use positive base, horizon and execution delay")
    # Open of row i+1 is simultaneous with decision i. Wait at least one whole bar.
    first = delay + 1
    last = first + horizon
    t = b.index.to_series()
    valid = t.shift(-last) - t == pd.Timedelta(minutes=base * last)
    entry = b.open.shift(-first)
    exit_price = b.open.shift(-last)
    return pd.DataFrame(
        {
            "entry_time": t + pd.Timedelta(minutes=base * delay),
            "entry_price": entry,
            "target_end": t + pd.Timedelta(minutes=base * (delay + horizon)),
            "exit_price": exit_price,
            "target_return": exit_price / entry - 1,
        }
    ).where(valid)


def build(candles, base, horizon, frames, delay=1, volume=True):
    b = candles[base]
    if b.empty or not b.index.is_monotonic_increasing or b.index.has_duplicates:
        raise ValueError("No valid ordered base bars")
    pieces = [b, sessions(b.index), targets(b, base, horizon, delay)]
    for tf in frames:
        f = feats(candles[tf], volume).astype("float32").add_prefix(f"t{tf}_")
        pieces.append(aligned(f, b.index, tf))
    out = pd.concat(pieces, axis=1)
    return out.replace([np.inf, -np.inf], np.nan).dropna(
        subset=["target_return", "target_end", *predictors(out)]
    )


def dataset(raw, base=15, horizon=4, frames=(15, 30, 60, 240), delay=1):
    return build(
        {tf: bars(raw, tf) for tf in set(frames) | {base}},
        base,
        horizon,
        frames,
        delay,
        raw.volume.notna().any(),
    )


def prepare(asset, start, end, base, horizon, frames, delay, limit, export_only=False):
    if (
        base not in TIMEFRAMES
        or not frames
        or base not in frames
        or any(k not in TIMEFRAMES or k < base for k in frames)
    ):
        raise ValueError("Include the base and only supported higher frames")
    frames = sorted(set(frames))
    chunks = {k: [] for k in frames}
    sources = []
    total = 0
    prev = None
    last = None
    if asset not in CRYPTO and base == 1440:
        raise ValueError("Use an intraday base for session markets")
    for month, raw in partitions(asset, start, end):
        if not export_only:
            if (
                last is not None and raw.index[0] - last > pd.Timedelta(days=7)
            ) or raw.index.to_series().diff().max() > pd.Timedelta(days=7):
                raise ValueError(
                    "Gap longer than a week. Select a contiguous date window or collect missing history."
                )
            last = raw.index[-1]
        total += len(raw) // base
        if not export_only and total > limit:
            raise ValueError(
                "Window exceeds base row limit. Narrow --start/--end or increase --max-rows on a larger computer."
            )
        sources.append(
            {
                "month": str(month),
                "rows": len(raw),
                "first": str(raw.index[0]),
                "last": str(raw.index[-1]),
            }
        )
        for tf in frames:
            if tf == 1440 and asset not in CRYPTO:
                b = session_days(raw if prev is None else pd.concat([prev, raw]), asset)
                b = b[b.index >= month]
                prev = raw.tail(1440)
            else:
                b = bars(raw, tf)
            if export_only:
                write_parquet(
                    b, ROOT / "candles" / asset / f"{tf}m" / f"{month:%Y-%m}.parquet"
                )
            else:
                chunks[tf].append(b)
        print(month.date(), len(raw), "observed minutes", flush=True)
    if not sources:
        raise ValueError("No matching minutes")
    if export_only:
        return
    candles = {k: pd.concat(v) for k, v in chunks.items()}
    volume = asset in CRYPTO
    df = build(candles, base, horizon, frames, delay, volume)
    if len(df) < 2000:
        raise ValueError(
            f"Only {len(df)} usable rows. Need 2000 after EMA200 warm-up on {max(frames)}m. Extend history or reduce --frames."
        )
    save_prepared(asset, df, base, horizon, frames, delay, sources)


def save_prepared(asset, df, base, horizon, frames, delay, sources):
    path = ROOT / "prepared" / f"{asset}.parquet"
    write_parquet(df, path)
    write_json(
        {
            "version": "0.2",
            "asset": asset,
            "base": base,
            "horizon": horizon,
            "frames": list(frames),
            "delay": delay,
            "features": predictors(df),
            "sources": sources,
            "sha256": digest(path),
        },
        path.with_suffix(".json"),
    )
    print(
        "Prepared",
        len(df),
        "samples",
        len(predictors(df)),
        "features",
        df.index.min(),
        df.index.max(),
    )

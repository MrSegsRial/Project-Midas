"""ATLAS. Input timestamps are candle availability times in UTC."""

from pathlib import Path
import numpy as np
import pandas as pd

FRAMES = (1, 5, 15, 30, 60, 240, 1440, 10080)
GROUPS = (
    "structure",
    "zones",
    "liquidity",
    "action",
    "trend",
    "statistics",
    "alignment",
)
OHLCV = ["open", "high", "low", "close", "volume"]


def validate(b):
    t = b.index
    if (
        b.empty
        or not t.is_monotonic_increasing
        or not t.is_unique
        or str(t.tz) != "UTC"
        or t.max() > pd.Timestamp("2026-01-01", tz="UTC")
    ):
        raise ValueError("ordered, unique UTC development bars required")


def aggregate(b, base, tf):
    """Require every constituent bar, including at DST, weekends and holidays."""
    validate(b)
    if base not in FRAMES or tf not in FRAMES or tf % base:
        raise ValueError("timeframe")
    if base == tf:
        return b[OHLCV]
    g = b.resample(
        f"{tf}min",
        closed="right",
        label="right",
        origin="epoch",
        offset="4D" if tf == 10080 else None,
    )
    x = g.agg(dict(open="first", high="max", low="min", close="last", volume="sum"))
    x["volume"] = x.volume.where(g.volume.count() == tf // base)
    return x[g.close.count() == tf // base]


def since(event):
    i = pd.Series(np.arange(len(event)), index=event.index)
    return i - i.where(event).ffill()


def pivots(b, radius):
    if type(radius) != int or radius < 1:
        raise ValueError("pivot radius")
    h, l = b.high, b.low
    # Last radius candles strictly below/above resolves ties in favour of the last pivot.
    top = h.shift(radius)
    low = l.shift(radius)
    return (
        top.where(
            (top == h.rolling(2 * radius + 1).max()) & (top > h.rolling(radius).max())
        ),
        low.where(
            (low == l.rolling(2 * radius + 1).min()) & (low < l.rolling(radius).min())
        ),
    )


def structure(b, r, a):
    ph, pl = pivots(b, r)
    c = b.close
    hi, lo = ph.ffill(), pl.ffill()

    def cross(x, p):
        level = p.ffill().shift()
        hit = (x > level) & (x.shift() <= level)
        return hit & (hit.groupby(p.notna().cumsum().shift(fill_value=0)).cumsum() == 1)

    br = cross(c, ph).astype(int) - cross(-c, -pl).astype(int)
    trend = br.where(br != 0).ffill().fillna(0)
    flip = br * trend.shift() < 0
    return dict(
        high=ph,
        low=pl,
        hh=ph > hi.shift(),
        lh=ph < hi.shift(),
        ll=pl < lo.shift(),
        hl=pl > lo.shift(),
        bos=br.where(~flip, 0),
        choch=br.where(flip, 0),
        mss=br.where(flip & (c.diff().abs() > a), 0),
        trend=trend,
        strength=br.rolling(24).sum() / 24,
        invalidation=flip,
        break_age=since(br != 0),
        from_high=(c - hi) / a,
        from_low=(c - lo) / a,
    )


def compute(
    b, groups=GROUPS, base=15, internal=2, external=8, width=0.25, n=32, volume=True
):
    validate(b)
    if (
        base not in FRAMES
        or not set(groups) <= set(GROUPS)
        or n < 12
        or width <= 0
        or internal >= external
    ):
        raise ValueError("ATLAS configuration")
    b = b[OHLCV]
    c, h, l, o = b.close, b.high, b.low, b.open
    spread = (h - l).replace(0, np.nan)
    a = (
        pd.concat([h - l, (h - c.shift()).abs(), (l - c.shift()).abs()], axis=1)
        .max(axis=1)
        .rolling(14)
        .mean()
        .replace(0, np.nan)
    )
    body = c - o
    ret = np.log(c).diff()
    upper = (h - np.maximum(c, o)) / spread
    lower = (np.minimum(c, o) - l) / spread
    comp = spread.rolling(5).mean() < 0.75 * a
    out = {}

    def add(group, **data):
        if group in groups:
            out.update({"a_" + group + "_" + k: v for k, v in data.items()})

    if set(groups) & {"structure", "liquidity", "zones", "action"}:
        inner = structure(b, internal, a)
        outer = structure(b, external, a)
        for name, s in [("i", inner), ("e", outer)]:
            add("structure", **{name + "_" + k: v for k, v in s.items()})
        add(
            "structure",
            compression=comp,
            expansion=spread > 1.5 * a,
            acceleration=c.diff(4).diff(4) / a,
            decelerating=c.diff(4).abs().diff(4) < 0,
        )
        for side, sign in [("high", 1), ("low", -1)]:
            p = inner[side]
            level = p.ffill()
            old = level.shift()
            age = since(p.notna())
            tol = width * a
            zone = p.notna().cumsum()
            touch = (h >= level - tol) & (l <= level + tol) & (age > 0)
            dist = sign * (c - level) / a
            broken = dist > width
            confirm = broken & (broken.groupby(zone).shift(fill_value=False))
            flipped = confirm.groupby(zone).cummax()
            after = flipped.groupby(zone).shift(fill_value=False)

            def fields(group, **kw):
                add(group, **{side + "_" + k: v for k, v in kw.items()})

            fields(
                "zones",
                level=level,
                width=tol,
                distance=dist,
                age=age,
                decay=np.exp(-age / n),
                touches=touch.groupby(zone).cumsum(),
                last_touch=since(touch).where(touch.groupby(zone).cummax()),
                rejection=(-dist).clip(lower=0).where(touch, 0).groupby(zone).cummax(),
                reversed=flipped,
                confirmed=confirm & ~after,
                retest=touch & after & (dist >= 0),
                failed=after & (dist < -width),
            )
            wick = upper if sign == 1 else lower
            sweep = (sign * (b[side] - old) > 0) & (sign * (c - old) < 0)
            eq = (p - old).abs() <= tol
            fields(
                "liquidity",
                equal=eq,
                pool=eq.groupby(zone).cummax(),
                sweep=sweep,
                wick=wick,
                stop_run=sweep & (wick > 0.5),
            )
            back = p.dropna()
            prior = back.shift().reindex(p.index)
            before = back.shift(2).reindex(p.index)
            fields(
                "action",
                double=eq,
                shoulders=((before - p).abs() <= tol)
                & (sign * (prior - p) > tol)
                & (sign * (prior - before) > tol),
            )
        for tf, prefix in [(1440, "day"), (10080, "week")]:
            if tf >= base:
                prev = aggregate(b, base, tf).reindex(
                    b.index,
                    method="ffill",
                    tolerance=pd.Timedelta(minutes=tf) - pd.Timedelta("1ns"),
                )
                add("zones", **{prefix + "_high": prev.high, prefix + "_low": prev.low})
        session = (b.index - pd.Timedelta(minutes=base)).floor("8h")
        add(
            "zones",
            session_high=h.groupby(session).cummax(),
            session_low=l.groupby(session).cummin(),
        )
    if "liquidity" in groups:
        for sign, name in [(1, "bull"), (-1, "bear")]:
            hi, lo = (h, l) if sign == 1 else (-l, -h)
            contiguous = b.index.to_series().diff(2) == pd.Timedelta(minutes=2 * base)
            gap = (lo > hi.shift(2)) & contiguous
            start = hi.shift(2).where(gap).ffill()
            top = lo.where(gap).ffill()
            remaining = (lo.groupby(gap.cumsum()).cummin() - start).clip(lower=0)
            candidate = (
                (sign * body.shift() < 0)
                & (sign * body > a)
                & (sign * c > hi.shift())
                & contiguous
            )
            floor = lo.shift().where(candidate).ffill()
            ceiling = hi.shift().where(candidate).ffill()
            mitigated = (
                lo.where(~candidate)
                .groupby(candidate.cumsum())
                .cummin()
                .groupby(candidate.cumsum())
                .ffill()
            )
            add(
                "liquidity",
                **{
                    name + "_" + k: v
                    for k, v in dict(
                        gap=gap,
                        edge=sign * start,
                        width=(top - start) / a,
                        remaining=remaining / a,
                        filled=remaining == 0,
                        partial=(remaining > 0) & (remaining < top - start),
                        block=candidate,
                        mitigated=(mitigated <= ceiling) & (mitigated >= floor),
                        invalid=mitigated < floor,
                    ).items()
                },
            )
        add(
            "liquidity",
            displacement=body / a,
            position=(c - l.rolling(n).min())
            / (h.rolling(n).max() - l.rolling(n).min()),
        )
    if "action" in groups:
        s = np.sign(body)
        add(
            "action",
            engulf=(body * body.shift() < 0)
            & (body.abs() >= body.shift().abs())
            & ((o - c.shift()) * s <= 0)
            & ((c - o.shift()) * s >= 0),
            inside=(h < h.shift()) & (l > l.shift()),
            outside=(h > h.shift()) & (l < l.shift()),
            pin=(upper > 2 / 3) | (lower > 2 / 3),
            rejection=lower - upper,
            doji=body.abs() <= 0.1 * spread,
            run=s * (1 + s.groupby(s.ne(s.shift()).cumsum()).cumcount()),
            ratio=body / spread,
            momentum=c.diff(4) / a,
            exhaustion=(c.diff(4) * body < 0) & (c.diff(4).abs() > a),
            gap=(o - c.shift()) / a,
            compressed=comp,
            release=comp.shift(fill_value=False) & (spread > 1.5 * a),
            triangle=(h.rolling(8).max().diff(8) < 0)
            & (l.rolling(8).min().diff(8) > 0),
            channel=(h.rolling(8).max().diff(8) - l.rolling(8).min().diff(8)).abs()
            < a * 0.5,
        )
    if "trend" in groups:
        i = pd.Series(np.arange(len(c)), index=c.index, dtype=float)
        log = np.log(c)
        slope = log.rolling(n).cov(i) / i.rolling(n).var()
        fit = log.rolling(n).mean() + slope * (n - 1) / 2
        r2 = log.rolling(n).corr(i).pow(2).clip(0, 1)
        sigma = log.rolling(n).std() * (1 - r2) ** 0.5
        ema = lambda k: c.ewm(span=k, adjust=False).mean()
        ma = ema(9)
        sep = ma - ema(50)
        macd = ema(12) - ema(26)
        rsi = (
            c.diff().clip(lower=0).rolling(14).sum() / c.diff().abs().rolling(14).sum()
        )
        div = lambda x: np.sign(c.diff(8)) * np.sign(x.diff(8)) < 0
        add(
            "trend",
            slope=slope,
            quality=r2,
            line=np.exp(fit),
            top=np.exp(fit + 2 * sigma),
            bottom=np.exp(fit - 2 * sigma),
            projection=(log - fit.shift() - slope.shift()) / sigma.shift(),
            strength=slope * n / ret.rolling(n).std(),
            ema_slope=ma.diff(3) / a,
            separation=sep / a,
            alignment=np.sign(sep) + np.sign(ema(50) - ema(200)),
            persistence=np.sign(ret).rolling(n).mean(),
            reversal=sep * sep.shift() < 0,
            rsi_div=div(rsi),
            macd_div=div(macd),
            momentum_div=div(c.diff(4)),
        )
    if "statistics" in groups:
        w = ret.rolling(n)
        vol = w.std()
        p = (ret > 0).rolling(n).mean().clip(1e-9, 1 - 1e-9)
        add(
            "statistics",
            autocorr=w.corr(ret.shift()),
            skew=w.skew(),
            kurt=w.kurt(),
            vol=vol,
            cluster=ret.abs().rolling(n).corr(ret.abs().shift()),
            percentile=vol.rolling(n * 4).rank(pct=True),
            entropy=-p * np.log2(p) - (1 - p) * np.log2(1 - p),
            hurst=np.log(logdiff(c, 8).rolling(n).std() / vol) / np.log(8),
            reversion=(c - c.rolling(n).mean()) / c.rolling(n).std(),
            vol_shift=vol / vol.shift(n),
            drawdown=c / c.rolling(n).max() - 1,
            change_point=(w.mean() - w.mean().shift(n)).abs()
            / (vol.shift(n) * np.sqrt(2 / n)),
            transition=(vol > vol.shift(n)).astype(int).diff(),
        )
        if volume:
            add(
                "statistics",
                volume_z=(b.volume - b.volume.rolling(n).mean())
                / b.volume.rolling(n).std(),
            )
    if "alignment" in groups:
        trends = {}
        for tf in sorted({base, 60, 240, 1440, 10080}):
            if tf < base:
                continue
            bar = aggregate(b, base, tf)
            trend = structure(bar, internal, (bar.high - bar.low).replace(0, np.nan))[
                "trend"
            ]
            trends[str(tf)] = trend.reindex(
                b.index,
                method="ffill",
                tolerance=pd.Timedelta(minutes=tf) - pd.Timedelta("1ns"),
            )
        matrix = pd.DataFrame(trends)
        add(
            "alignment",
            **trends,
            agreement=matrix.mean(axis=1).abs(),
            disagreement=matrix.std(axis=1),
            available=matrix.count(axis=1),
        )
    return (
        pd.DataFrame(out, index=b.index)
        .replace([np.inf, -np.inf], np.nan)
        .astype("float32")
    )


def logdiff(c, k):
    return np.log(c).diff(k)


def cross(close, other, minutes=15, ttl=15, n=32):
    """External index must be first public availability, not reference period."""
    validate(other)
    if ttl < 0 or not other.index.is_monotonic_increasing:
        raise ValueError("availability")
    aligned = other.reindex(
        close.index, method="ffill", tolerance=pd.Timedelta(minutes=ttl)
    )
    valid = close.index.to_series().diff() == pd.Timedelta(minutes=minutes)
    x = close.pct_change(fill_method=None).where(valid)
    y = aligned.pct_change(fill_method=None).where(valid)
    return pd.DataFrame(
        dict(
            corr=x.rolling(n).corr(y),
            relative=(x - y).rolling(n).sum(),
            diverge=np.sign(x) * np.sign(y),
            vol=x.rolling(n).std() / y.rolling(n).std(),
            lag=x.rolling(n).corr(y.shift()),
            regime=y.rolling(n).mean() / y.rolling(n).std(),
            value=aligned,
        ),
        index=close.index,
    ).replace([np.inf, -np.inf], np.nan)


def inputs(b, c, source):
    from study import signature
    from market import digest, write_parquet

    files = {k: digest(Path(v["path"])) for k, v in c.get("cross", {}).items()}
    key = signature(
        [
            digest(Path(__file__)),
            source,
            c.get("atlas", []),
            c.get("atlas_options", {}),
            c.get("cross", {}),
            files,
            c["asset"],
            c["base"],
        ]
    )
    cache = Path("runs/cache") / (key + ".parquet")
    c["atlas_key"] = key
    if (
        c.get("cache", True)
        and cache.exists()
        and cache.with_suffix(".sha256").exists()
        and digest(cache) == cache.with_suffix(".sha256").read_text()
    ):
        return pd.read_parquet(cache)
    result = compute(
        b,
        c.get("atlas", []),
        base=c["base"],
        volume=c["asset"] in ("BTCUSDT", "ETHUSDT"),
        **c.get("atlas_options", {}),
    )
    for name, feed in c.get("cross", {}).items():
        if not name.isidentifier():
            raise ValueError("feed name")
        df = pd.read_csv(feed["path"])
        if (
            list(df) != ["available_utc", "value"]
            or not df.available_utc.str.endswith("Z").all()
        ):
            raise ValueError("expected available_utc,value")
        other = pd.Series(
            df.value.to_numpy(float), index=pd.to_datetime(df.available_utc, utc=True)
        )
        result = result.join(
            cross(b.close, other, c["base"], feed["ttl"]).add_prefix("x_" + name + "_")
        )
    result = result.clip(-1e8, 1e8).astype("float32")
    if c.get("cache", True):
        write_parquet(result, cache)
        cache.with_suffix(".sha256").write_text(digest(cache))
    return result

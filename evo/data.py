"""Market-only feature construction, separate post-entry labels and purged blocks."""

from pathlib import Path
import json
import numpy as np
import pandas as pd
import atlas
import features
from market import digest
from research import targets
from study import signature, split, config
from ascension import select

LENGTHS = (8, 16, 32, 64, 96, 128, 192, 256, 384, 512)
HORIZONS = (15, 30, 60, 120, 240, 480, 1440)
GROUPS = (
    "hierarchy",
    "supply",
    "wyckoff",
    "volume",
    "distribution",
    "clock",
    "context",
    "economic",
)


def advanced(b, raw, groups, crypto=True, frames=(30, 60, 240, 1440, 10080), base=15):
    atlas.validate(b)
    if not set(groups) <= set(GROUPS):
        raise ValueError("unknown group")
    c, h, l, v = b.close, b.high, b.low, b.volume
    r = c.pct_change(fill_method=None)
    a = (h - l).rolling(14).mean().replace(0, np.nan)
    out = {}

    def add(group, **kw):
        if group in groups:
            out.update({"e_" + group + "_" + k: z for k, z in kw.items()})

    if "hierarchy" in groups or "supply" in groups:
        small = atlas.structure(b, 2, a)
        large = atlas.structure(b, 8, a)
        add(
            "hierarchy",
            hierarchy=small["trend"] + 2 * large["trend"],
            quality=small["bos"] * c.diff() / a,
            shift_quality=small["choch"] * c.diff() / a,
            failed=(small["bos"].shift() * c.diff() < -a),
            exhausted=(small["trend"] * r < 0) & (r.abs() > r.rolling(32).std()),
        )
        for side, s in [("high", 1), ("low", -1)]:
            p = small[side]
            level = p.ffill()
            age = atlas.since(p.notna())
            dist = s * (b[side] - level) / a
            hit = (dist >= -0.25) & (age > 0)
            count = hit.groupby(p.notna().cumsum()).cumsum()
            invalid = (s * (c - level) > 0.25 * a).groupby(p.notna().cumsum()).cummax()
            add(
                "supply",
                **{
                    side + "_" + k: z
                    for k, z in dict(
                        fresh=(count == 0) & ~invalid & level.notna(),
                        strength=(1 + count) * np.exp(-age / 32) * (~invalid),
                        penetration=dist.clip(lower=0),
                        overlap=(large[side].ffill() - level).abs() < 0.5 * a,
                        invalid=invalid,
                    ).items()
                },
            )
    if "wyckoff" in groups or "volume" in groups:
        if not crypto:
            raise ValueError("requires actual traded volume")
        rel = v / v.rolling(32).mean().replace(0, np.nan)
        top = h.shift().rolling(32).max()
        bot = l.shift().rolling(32).min()
        spring = (l < bot) & (c > bot)
        up = (h > top) & (c < top)
        compress = (top - bot) < 6 * a
        flow = (np.sign(r) * v).rolling(12).sum()
        bull = c > c.shift(64)
        add(
            "wyckoff",
            accumulation=compress & ~bull & (flow > 0),
            distribution=compress & bull & (flow < 0),
            reaccumulation=compress & bull & (flow > 0),
            redistribution=compress & ~bull & (flow < 0),
            sell_climax=(rel > 2) & (r < 0) & (l < bot),
            buy_climax=(rel > 2) & (r > 0) & (h > top),
            spring=spring,
            upthrust=up,
            secondary=((spring | up).shift().rolling(8).sum() > 0)
            & (rel < 1)
            & (((c - bot).abs() < a) | ((top - c).abs() < a)),
            strength=(c > top) & (rel > 1),
            weakness=(c < bot) & (rel > 1),
        )
        price = (h + l + c) / 3
        day = (b.index - pd.Timedelta(minutes=base)).normalize()
        avwap = (price * v).groupby(day).cumsum() / v.groupby(day).cumsum()
        local = (
            sum(
                v.shift(i).where((price.shift(i) - c).abs() <= a * 0.5, 0)
                for i in range(32)
            )
            / v.rolling(32).sum()
        )
        add(
            "volume",
            relative=rel,
            spike=rel > 2,
            divergence=flow * c.diff(12) < 0,
            exhaustion=(rel < 0.6) & (r.abs() > r.rolling(32).std()),
            momentum=(v * r).rolling(12).sum() / v.rolling(12).sum(),
            vwap=c / ((price * v).rolling(32).sum() / v.rolling(32).sum()) - 1,
            anchored=c / avwap - 1,
            profile=local,
            high_area=local > 0.4,
            low_area=local < 0.1,
            confirm=((c > top) | (c < bot)) & (rel > 1.5),
            acceleration=rel.diff().diff(),
        )
    add(
        "distribution",
        efficiency=c.diff(32).abs() / c.diff().abs().rolling(32).sum(),
        acceleration=r.diff(),
        decay=r.abs().rolling(4).mean().diff(4),
        tail=(r.abs() > r.rolling(32).std().shift() * 2).rolling(64).mean(),
    )
    if "clock" in groups:
        t = b.index
        sessions = features.sessions(t).filter(like="session_")
        add(
            "clock",
            overlap=sessions.sum(axis=1),
            weekday=t.weekday,
            month_end=t.is_month_end,
            weekend=t.weekday >= 5,
        )
        for name, zone in [
            ("ny", "America/New_York"),
            ("london", "Europe/London"),
            ("asia", "Asia/Tokyo"),
        ]:
            local = t.tz_convert(zone)
            add(
                "clock",
                **{
                    name + "_open": (local.weekday < 5) & (local.hour == 8),
                    name + "_close": (local.weekday < 5) & (local.hour == 16),
                },
            )
    if "context" in groups:
        for tf in frames:
            if tf < base:
                raise ValueError("use a smaller decision base")
            bar = atlas.aggregate(b, base, tf)
            ph, pl = atlas.pivots(bar, 2)
            g = pd.DataFrame(
                dict(
                    vol=bar.close.pct_change(fill_method=None).rolling(8).std(),
                    momentum=bar.close.pct_change(4, fill_method=None),
                    resistance=bar.close / ph.ffill() - 1,
                    support=bar.close / pl.ffill() - 1,
                )
            )
            out.update(
                features.aligned(g, b.index, tf).add_prefix(f"e_context_{tf}_").items()
            )
    if "economic" in groups:
        add(
            "economic",
            upcoming=raw.s_until_min.between(0, 60).where(raw.s_until_min.notna()),
            recent=raw.s_since_min.between(0, 60).where(raw.s_since_min.notna()),
            impact=raw.s_prior_event_rms15,
            policy_inflation=raw.s_policy_direction * np.sign(raw.s_CPI_change),
            missing=raw.filter(regex="^s_.*_missing$").mean(axis=1),
        )
    return (
        pd.DataFrame(out, index=b.index)
        .astype("float32")
        .replace([np.inf, -np.inf], np.nan)
    )


def condition(b):
    r = np.log(b.close).diff()
    v = r.rolling(32).std()
    z = r.rolling(32).sum() / (v * np.sqrt(32)).replace(0, np.nan)
    return pd.DataFrame(
        dict(
            strong_up=z >= 1.5,
            weak_up=z.between(0.5, 1.5, inclusive="left"),
            strong_down=z <= -1.5,
            weak_down=z.between(-1.5, -0.5, inclusive="right"),
            sideways=z.abs() < 0.5,
            high=v > v.shift().rolling(128).quantile(0.75),
            low=v < v.shift().rolling(128).quantile(0.25),
            expansion=v > 1.25 * v.shift(16),
            contraction=v < 0.8 * v.shift(16),
        ),
        index=b.index,
    )


def objectives(b, y, h, c, fee):
    t = targets(b, y, h, 1, c["base"])
    vol = b.close.pct_change(fill_method=None).rolling(32).std() * np.sqrt(h)
    atr = (
        pd.concat(
            [
                b.high - b.low,
                (b.high - b.close.shift()).abs(),
                (b.low - b.close.shift()).abs(),
            ],
            axis=1,
        )
        .max(axis=1)
        .rolling(14)
        .mean()
        / b.close
    )
    band = {
        "cost": fee,
        "fixed": c["fixed_bp"] / 1e4,
        "atr": atr * c["factor"],
        "volatility": vol * c["factor"],
        "adjusted": np.maximum(fee, vol * c["factor"]),
    }[c["label"]]
    band = pd.Series(band, index=b.index)
    r = y.target_return
    t["move"] = (r.abs() > band).astype(float)
    t["up"] = (r > 0).astype(float).where(t["move"] == 1)
    t["class"] = np.select([r < -band, r > band], [0, 2], 1)
    t["expand"] = (t.volatility > vol * 100).astype(float)
    for name, source, sign in [("upper", b.high, 1), ("lower", b.low, -1)]:
        times = pd.Series(float(h + 1), index=b.index)
        for k in range(1, h + 1):
            hit = (source.shift(-1 - k) / y.entry_price - 1) * sign >= c[
                "barrier_bp"
            ] / 1e4
            times = times.mask(hit & (times > h), k)
        times = times.mask(((r * sign) >= c["barrier_bp"] / 1e4) & (times > h), h)
        t[name] = (times <= h).astype(float)
        t[name + "_time"] = times.where(times <= h) * c["base"]
    return t.where(y.ready & band.notna() & vol.notna()), band


def choose(x, fit, limit=0.995):
    d = x.iloc[fit]
    constant = d.fillna(0).nunique() <= 1
    keep = list(d.columns[~constant])
    if not keep:
        raise ValueError("no variable inputs")
    # Deterministic evenly spaced fit rows bound the cost on decade-long windows.
    mat = d[keep].iloc[:: max(1, len(d) // 8192)].fillna(0).to_numpy(float)
    with np.errstate(invalid="ignore", divide="ignore"):
        corr = np.abs(np.corrcoef(mat.T))
    redundant = {}
    selected = []
    for j, k in enumerate(keep):
        if selected and np.nan_to_num(corr[j, selected]).max() > limit:
            redundant[k] = keep[selected[np.nanargmax(corr[j, selected])]]
        else:
            selected.append(j)
    return [keep[j] for j in selected], dict(
        constant=list(d.columns[constant]),
        redundant=redundant,
        missing=d.isna().mean().to_dict(),
    )


def load(c):
    base = c["base"]
    horizon = c["minutes_ahead"]
    seq = c["seq"]
    if (
        horizon not in HORIZONS
        or horizon % base
        or seq not in LENGTHS
        or c["match"] < seq
        or c["fold"] not in range(4)
    ):
        raise ValueError("horizon, fold or sequence")
    h = horizon // base
    root = Path(c["data"]) / c["asset"]
    m = json.loads((root / "manifest.json").read_text())
    snap = Path(m.get("snapshot", "snapshots/walk/" + c["asset"]))
    fp = snap / "frame.parquet"
    if (
        m["reserve_from"] != "2026-01-01"
        or m["base_minutes"] != base
        or m["delay"] != 1
        or digest(fp) != m["source"]
        or digest(root / "inputs.parquet") != m["files"]["inputs.parquet"]
    ):
        raise ValueError("dataset mismatch")
    minute = snap / "minute.parquet"
    sha = (
        m.get("minute")
        or json.loads((snap / "manifest.json").read_text())["minute_sha256"]
    )
    if digest(minute) != sha:
        raise ValueError("minute mismatch")
    x = pd.read_parquet(root / "inputs.parquet")
    b = pd.read_parquet(fp, columns=atlas.OHLCV + ["regime", "ready"]).reindex(x.index)
    atlas.validate(b)
    if (
        b.index.max().year >= 2026
        or list(x) != m["modes"]["combined"]
        or any(k.startswith(("target", "exit", "entry")) for k in x)
    ):
        raise ValueError("schema or seal")
    y = features.targets(b, base, h, 1)
    y["ready"] = (
        b.ready
        & y.target_end.notna()
        & (y.target_end < pd.Timestamp("2026-01-01", tz="UTC"))
    )
    fee = sum(c["costs"][c["asset"]].values()) / 1e4
    if fee < 0 or min(c["costs"][c["asset"]].values()) < 0:
        raise ValueError("cost")
    target, band = objectives(b, y, h, c, fee)
    y["ready"] &= target["class"].notna()
    y["close"] = b.close
    y["regime"] = b.regime
    y["rule"] = np.sign(x[f"t{base}_ema50"] - x[f"t{base}_ema9"])
    boundaries = config()["boundaries"]
    left, right = boundaries[c["fold"] : c["fold"] + 2]
    blocks = split(y, left, right)
    blocks = select(
        y, x[m["modes"]["technical"]].to_numpy(), blocks, c["match"], base=base
    )
    window = c["months"]
    older = np.array([], dtype=int)
    if window:
        edge = pd.Timestamp(left, tz="UTC") - pd.DateOffset(months=3 + window)
        if x.index.min() > edge + pd.Timedelta(days=2):
            raise ValueError("insufficient history, expand first")
        older = blocks[0][x.index[blocks[0]] < edge]
        blocks[0] = blocks[0][x.index[blocks[0]] >= edge]
    blocks = select(
        y,
        x[m["modes"]["technical"]].to_numpy(),
        blocks,
        c["match"],
        limit=c["smoke"],
        base=base,
    )
    if window and c["replay"] and len(older):
        ids = np.random.default_rng(c["seed"]).choice(
            older, min(c["replay"], len(older)), replace=False
        )
        blocks[0] = np.sort(np.r_[ids, blocks[0]])
    cut = blocks[3][len(blocks[3]) // 2]
    blocks = blocks[:3] + [
        blocks[3][blocks[3] < cut],
        blocks[3][blocks[3] >= cut],
        blocks[-1],
    ]
    for i in range(len(blocks) - 1):
        edge = x.index[blocks[i + 1][0]] - pd.Timedelta(minutes=base * c["embargo"])
        blocks[i] = blocks[i][y.target_end.iloc[blocks[i]].to_numpy() < edge]
    if min(map(len, blocks)) < 40:
        raise ValueError("insufficient purged samples")
    fit = blocks[0]
    data = x[m["modes"][c["mode"]]]
    if c["groups"]:
        new = advanced(
            b, x, c["groups"], c["asset"].endswith("USDT"), c["frames"], base
        )
        if c.get("columns"):
            new = new[c["columns"]]
        data = pd.concat([data, new, new.isna().add_suffix("_missing")], axis=1)
    if c.get("atlas") or c.get("cross"):
        a = atlas.inputs(b, c, m["source"])
        data = pd.concat([data, a, a.isna().add_suffix("_missing")], axis=1)
    names, report = choose(data, fit, c["correlation"])
    if c["transfer"] != "full":
        prior = Path("runs/evolution/jobs") / c["parent"]
        old = json.loads((prior / "dataset.json").read_text())
        names = old["features"]
        if not set(names) <= set(data.columns):
            raise ValueError("unavailable transfer features")
    vals = data[names].fillna(0).to_numpy("float32")
    if not np.isfinite(vals).all():
        raise ValueError("nonfinite")
    context = condition(b)
    context["atr"] = x[f"t{base}_atr14"]
    context["economic"] = (
        x.s_until_min.between(0, 60).astype(float).where(x.s_until_min.notna(), -1)
    )
    context["quality"] = 1 - x.filter(regex="^s_.*_missing$").mean(axis=1)
    context["htf"] = x.get("t240_trend", np.nan)
    context["band"] = band
    report.update(
        blocks={
            k: dict(
                first=str(x.index[ix[0]]),
                last=str(x.index[ix[-1]]),
                last_target=str(y.target_end.iloc[ix].max()),
                rows=len(ix),
                counts=np.bincount(
                    target["class"].iloc[ix].astype(int), minlength=3
                ).tolist(),
            )
            for k, ix in zip(
                ("fit", "validation", "stack", "calibration", "policy", "test"), blocks
            )
        },
        features=names,
        source=digest(root / "manifest.json"),
        minute=sha,
        market=m["source"],
        rows=len(x),
        first=str(x.index[0]),
        end=str(x.index[-1]),
    )
    report["version"] = signature([report["source"], sha, c.get("atlas_key"), names])
    return vals, target, y, b, context, blocks, fee, minute, report

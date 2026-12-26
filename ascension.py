"""One independently resumable experiment per invocation."""

import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from engine import Progress, hardware, run_fold, seal
from market import digest, write_json
from study import signature, config
from sentinel.dataset import load
from risk import evaluate
from infer import Bundle


def validate(c):
    if (
        any(
            type(c[k]) != int or c[k] < 1
            for k in (
                "ORACLE",
                "PROPHET",
                "layers",
                "heads",
                "seq",
                "epochs",
                "patience",
                "rounds",
                "batch",
            )
        )
        or c["PROPHET"] % c["heads"]
        or not 0 <= c["dropout"] < 1
        or not 0 < c["decay"] <= 1
        or c["lr"] <= 0
        or c["clip"] <= 0
        or c["weight_decay"] < 0
        or c["optimizer"] not in ["AdamW", "Adam"]
    ):
        raise ValueError("invalid architecture or optimizer")


def select(df, x, blocks, seq, years=None, limit=False):
    ok = np.isfinite(x).all(1)
    mask = pd.Series(ok, index=df.index).rolling(seq).sum().eq(
        seq
    ) & df.index.to_series().diff(seq - 1).eq(pd.Timedelta(minutes=15 * (seq - 1)))
    result = [b[mask.to_numpy()[b]] for b in blocks]
    if years:
        start = df.index[result[1][0]] - pd.DateOffset(years=years)
        if df.index.min() > start + pd.Timedelta(days=2):
            raise ValueError("Insufficient window history")
        result[0] = result[0][df.index[result[0]] >= start]
    if limit:
        result = [b[-n:] for b, n in zip(result, [1536, 384, 768, 384, 512])]
    if min(map(len, result)) < 100:
        raise ValueError("insufficient continuous windows")
    return result


def guards(a):
    if not (
        0 < a.budget <= 10
        and 0 <= a.spent < a.budget
        and 0 < a.minutes < 10000
        and 0 <= a.rate < 100
        and (a.rate or a.cpu)
    ):
        raise ValueError("set positive all-in hourly rate and remaining budget")
    return min(a.minutes, 60 * (a.budget - a.spent) / a.rate if a.rate else a.minutes)


def auxiliary(c, x, y, blocks, folder):
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler
    from sklearn.metrics import mean_absolute_error

    fit, test = blocks[0], blocks[-1]
    scale = StandardScaler().fit(x[fit])
    r = y.target_return * 1e4
    # future realized RMS over the holding interval using adjacent 15m opens
    changes = y.entry_price.pct_change(fill_method=None) * 1e4
    volatility = (
        changes.pow(2).rolling(c["horizon"]).mean().shift(-c["horizon"]).pow(0.5)
    )
    res = {}
    for k in c["objectives"]:
        target = {"return": r, "magnitude": r.abs(), "volatility": volatility}[
            k
        ].to_numpy()
        train = fit[np.isfinite(target[fit])]
        check = test[np.isfinite(target[test])]
        if not len(check) or not len(train):
            continue
        model = Ridge(alpha=100).fit(scale.transform(x[train]), target[train])
        pred = model.predict(scale.transform(x[check]))
        res[k] = dict(
            n=len(check),
            mae_bp=float(mean_absolute_error(target[check], pred)),
            zero_mae_bp=float(abs(target[check]).mean()),
        )
        np.savez(
            folder / (k + ".npz"),
            mean=scale.mean_,
            scale=scale.scale_,
            coef=model.coef_,
            bias=model.intercept_,
        )
    return res


def main():
    start = time.monotonic()
    p = argparse.ArgumentParser()
    p.add_argument("stage", type=int, choices=range(7))
    for k, v in dict(
        rate=0.0, spent=0.0, minutes=15.0, budget=10.0, half_life=0.0
    ).items():
        p.add_argument("--" + k, type=float, default=v)
    for k in ("asset", "mode", "size", "config", "job", "data"):
        p.add_argument("--" + k)
    for k in ("seed", "years", "horizon", "fold"):
        p.add_argument("--" + k, type=int)
    p.add_argument("--cpu", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(2)
    if a.stage == 6:
        d = Path(a.job)
        seal(d)
        b = Bundle(d / "bundle")
        output = b.predict(json.loads((d / "bundle/example.json").read_text()))
        row = pd.read_parquet(d / "predictions.parquet").iloc[-1]
        for n, v in output.items():
            np.testing.assert_allclose(
                v, [row[f"{n}_{i}"] for i in range(3)], atol=2e-5, rtol=0
            )
        print("Verified portable predictions", output)
        return
    if a.stage == 0 and a.size:
        raise ValueError("stage 0 uses fixed smoke size")
    if a.cpu and a.stage > 1:
        raise ValueError("CPU is smoke only")
    minutes = guards(a)
    device = "cpu" if a.cpu else "cuda"
    hw = hardware(device)
    print(hw)
    if not a.cpu and torch.cuda.get_device_properties(0).total_memory < 22 * 2**30:
        raise RuntimeError("Insufficient GPU memory")
    cfg = json.loads(Path(a.config or "ascension.json").read_text())
    cfg.update(
        {
            k: getattr(a, k)
            for k in ("asset", "mode", "seed", "fold", "horizon")
            if getattr(a, k) != None
        }
    )
    asset, mode, h, fold = (cfg[k] for k in ("asset", "mode", "horizon", "fold"))
    if (
        asset not in ("BTCUSDT", "ETHUSDT", "EURUSD", "XAUUSD")
        or mode not in ("sentinel", "technical", "combined")
        or h not in (1, 4, 16, 96)
        or fold not in range(4)
    ):
        raise ValueError("invalid data selection")
    if cfg["daily_finance_bps"] < 0 or a.years is not None and a.years <= 0:
        raise ValueError("invalid finance/window")
    size = a.size or ["baseline", "small", "small", "small", "medium", "large"][a.stage]
    if a.stage < 4 and size != "baseline" and size != "small":
        raise ValueError("choose stage 4 or 5")
    if size in ("large", "10M", "20M") and a.stage != 5:
        raise ValueError("stage 5 only")
    c = config()
    c.update(cfg)
    c["rounds"], c["ORACLE"], c["PROPHET"] = cfg["sizes"][size]
    if a.stage == 0 or a.cpu:
        c.update(rounds=6, ORACLE=16, PROPHET=16, epochs=1, batch=64)
    validate(c)
    root = Path(a.data or "runs/sentinel/training") / asset
    meta = json.loads((root / "manifest.json").read_text())
    snaps = Path(meta.get("snapshot", f"snapshots/walk/{asset}"))
    minute_hash = (
        meta.get("minute")
        or json.loads((snaps / "manifest.json").read_text())["minute_sha256"]
    )
    if (
        digest(snaps / "minute.parquet") != minute_hash
        or digest(snaps / "frame.parquet") != meta["source"]
        or meta["reserve_from"] != "2026-01-01"
        or meta["delay"] != c["delay"]
    ):
        raise ValueError("snapshot mismatch")
    cols = meta["modes"][mode]
    x, y, blocks = load(root, mode, h, fold)
    if len(cols) != x.shape[1] or y.index.max() >= pd.Timestamp("2026-01-01", tz="UTC"):
        raise ValueError("schema or sealed period")
    base = pd.read_parquet(
        snaps / "frame.parquet", columns=["close", "regime", "t15_ema9", "t15_ema50"]
    ).reindex(y.index)
    df = y.join(base).join(
        pd.DataFrame(x, index=y.index, columns=cols), rsuffix="_input"
    )
    blocks = select(
        df,
        pd.read_parquet(
            root / "inputs.parquet", columns=meta["modes"]["technical"]
        ).to_numpy(),
        blocks,
        c["seq"],
        a.years,
        a.stage <= 1,
    )
    c["costs_bps"].setdefault(
        asset, dict(c["costs_bps"]["BTCUSDT" if asset == "ETHUSDT" else "XAUUSD"])
    )
    c["costs_bps"][asset]["financing"] = c["daily_finance_bps"] * h / 96
    schema = signature([meta["schema"], cols, h, c["seq"], meta["delay"]])
    spec = dict(
        config=c,
        device=device,
        stage=a.stage,
        history=a.years,
        half_life=a.half_life,
        data=digest(root / "manifest.json"),
        schema=schema,
    )
    dest = Path("runs/lab") / (f"{a.stage}-{asset}-{mode}-" + signature(spec)[:14])
    dest.mkdir(parents=True, exist_ok=True)
    write_json(spec, dest / "spec.json")
    ctx = Progress(dest, device, minutes)
    ctx.start = start
    ctx.stop = start + minutes * 60
    ctx.check()
    event = ctx.event

    def update(*args, **kw):
        event(
            *args,
            **kw,
            estimated_usd=a.spent + (time.monotonic() - ctx.start) * a.rate / 3600,
        )

    ctx.event = update
    ctx.begin(dest.name)
    c.update(
        _columns=cols, _blocks=blocks, _schema=schema, _extra=["Average", "Weighted"]
    )
    if a.half_life:
        if a.half_life <= 0:
            raise ValueError("positive half life in days")
        t = df.index[blocks[0]]
        w = 2 ** ((t - t[-1]).total_seconds().to_numpy() / 86400 / a.half_life)
        c["_weights"] = w / w.mean()
    period = meta["folds"][str(h)][fold]
    try:
        run_fold(c, asset, df, period["start"], period["end"], dest, ctx, False)
    except torch.OutOfMemoryError:
        ctx.event("ALL", "OOM - reduce batch in new config")
        raise
    ctx.check()
    pred = pd.read_parquet(dest / "predictions.parquet")
    minute = pd.read_parquet(
        snaps / "minute.parquet",
        filters=[("time", ">=", pred.index[0]), ("time", "<=", pred.target_end.max())],
    )
    report = evaluate(pred, minute, c, asset)
    report["regression"] = auxiliary(c, x, y, blocks, dest)
    report["mean_disagreement"] = float(pred.disagreement.mean())
    report["hardware"] = hw
    report["constant_fit_features"] = [
        n for n, v in zip(cols, np.ptp(x[blocks[0]], axis=0)) if not v
    ]
    write_json(report, dest / "report.json")
    ctx.event(
        "ALL", "complete", accuracy=report["models"]["MIDAS"]["metrics"]["accuracy"]
    )
    print(dest)


if __name__ == "__main__":
    main()

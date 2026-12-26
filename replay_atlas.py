"""Export a compact static replay from a verified research job. No online prices."""

import json, argparse, sqlite3
from pathlib import Path
import pandas as pd
from atlas import compute, aggregate, OHLCV
from market import write_json, digest
from engine import seal


def build(job, root=Path("runs/sentinel/training")):
    seal(job)
    spec = json.loads((job / "spec.json").read_text())
    c = spec["config"]
    asset = c["asset"]
    d = root / asset / "manifest.json"
    if digest(d) != spec["data"]:
        raise ValueError("wrong training dataset")
    m = json.loads(d.read_text())
    src = Path(m.get("snapshot", f"snapshots/walk/{asset}")) / "frame.parquet"
    if digest(src) != m["source"]:
        raise ValueError("snapshot")
    bars = pd.read_parquet(src, columns=OHLCV)
    pred = pd.read_parquet(job / "predictions.parquet").tail(600)
    bars = bars.loc[: pred.index[-1]].tail(20000)
    report = json.loads((job / "report.json").read_text())
    models = ["SCOUT", "ORACLE", "PROPHET", "MIDAS"]
    gain = json.loads((job / "done.json").read_text()).get("gain", {})
    payload = dict(
        id=job.name,
        version=c.get("insight", "v0.5"),
        asset=asset,
        base=c["base"],
        date=json.loads((job / "status.json").read_text())["utc"][:10],
        cut=c["confidence"],
        gain=sorted(gain.items(), key=lambda x: -x[1])[:5],
        models={k: report["models"][k]["metrics"]["accuracy"] for k in models},
        frames={},
        forecasts={},
    )
    for r in pred.itertuples():
        payload["forecasts"][str(int(r.Index.timestamp()))] = [
            [round(getattr(r, k + "_" + str(j)), 6) for j in range(3)] for k in models
        ]
    payload["width"] = c.get("atlas_options", {}).get("width", 0.25)
    db = sqlite3.connect(
        (root.parent / "sentinel.sqlite").resolve().as_uri() + "?mode=ro"
        if (root.parent / "sentinel.sqlite").exists()
        else "file:runs/sentinel/sentinel.sqlite?mode=ro",
        uri=True,
    )
    events = db.execute(
        "select available,kind from releases join events on event=id where available between ? and ?",
        (int(bars.index[0].timestamp()), int(bars.index[-1].timestamp())),
    ).fetchall()
    db.close()
    for tf in sorted({c["base"], 30, 60, 240, 1440}):
        if tf < c["base"] or tf % c["base"]:
            continue
        b = aggregate(bars, c["base"], tf)
        if len(b) < 20:
            continue
        x = compute(
            b, base=tf, volume=asset.endswith("USDT"), **c.get("atlas_options", {})
        )
        fields = [
            "structure_i_" + k
            for k in ["high", "low", "hh", "hl", "lh", "ll", "bos", "choch", "trend"]
        ] + [
            "zones_high_level",
            "zones_low_level",
            "zones_high_width",
            "trend_line",
            "statistics_vol",
            "liquidity_high_sweep",
            "liquidity_low_sweep",
            "liquidity_bull_edge",
            "liquidity_bear_edge",
            "liquidity_bull_remaining",
            "liquidity_bear_remaining",
            "trend_quality",
            "trend_slope",
            "statistics_entropy",
        ]
        table = (
            b.join(x[["a_" + k for k in fields]].rename(columns=lambda k: k[2:]))
            .tail(600)
            .copy()
        )
        table.insert(0, "t", table.index.asi8 // 10**9)
        table["events"] = [
            " / ".join(k for ts, k in events if t - tf * 60 < ts <= t) for t in table.t
        ]
        payload["frames"][tf] = json.loads(
            table.to_json(orient="split", index=False, double_precision=7)
        )
    write_json(payload, job / "atlas.json")
    print(job / "atlas.json")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("job", type=Path)
    parser.add_argument("--root", type=Path, default=Path("runs/sentinel/training"))
    a = parser.parse_args()
    build(a.job, a.root)

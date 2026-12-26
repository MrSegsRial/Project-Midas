"""Versioned ablations for MIDAS. No fitting, normalization or evaluation."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from features import predictors, targets
from market import digest, write_json, write_parquet
from study import config, split

from .db import signature
from .features import sweep
from .reactions import START, STOP, history


def prepare(db, root, asset, horizons=(1, 4, 16, 96), base=None):
    base = base or Path("snapshots/walk") / asset
    raw = base / "frame.parquet"
    meta = json.loads((base / "manifest.json").read_text())
    cfg = config()
    if (
        digest(raw) != meta["frame_sha256"]
        or meta["end"] != STOP
        or cfg["boundaries"][-1] != STOP
        or cfg["base"] != 15
    ):
        raise ValueError("requires frozen v0.3 snapshot and 15-minute decisions")
    tf = meta.get("base_minutes", 15)
    tech = meta["features"]
    frames = pq.ParquetFile(raw)
    df = pd.concat(
        batch.to_pandas()
        for batch in frames.iter_batches(
            batch_size=8192, columns=["time", "open", "ready"] + tech
        )
    )
    if df.index.name != "time":
        df = df.set_index("time")
    df = df.loc[(df.index >= meta.get("start", START)) & (df.index < STOP)].copy()
    if predictors(df) != tech:
        raise ValueError("invalid predictor allowlist")
    events = history(root, asset)
    macro = pd.DataFrame(
        sweep(db, df.index.asi8 // 10**9, events), index=df.index
    ).astype("float32")
    mask = macro.isna().add_suffix("_missing").astype("uint8")
    s = macro.columns.tolist() + mask.columns.tolist()
    modes = {"technical": tech, "sentinel": s, "combined": tech + s}
    folder = Path(root) / "training" / asset
    write_parquet(pd.concat([df[tech], macro, mask], axis=1), folder / "inputs.parquet")
    folds = {}
    unsupported = {}
    for h in horizons:
        y = targets(df, tf, h, cfg["delay"])
        y["ready"] = df.ready & y.target_end.notna() & (y.target_end < STOP)
        if not y.ready.any():
            unsupported[h] = "No continuous labels across required market hours"
            print(asset, h, "bars unavailable:", unsupported[h])
            continue
        folds[h] = []
        for left, right in zip(cfg["boundaries"], cfg["boundaries"][1:]):
            blocks = split(y, left, right)
            folds[h].append(
                dict(
                    start=left,
                    end=right,
                    **{
                        name: {
                            "first": int(ix[0]),
                            "last": int(ix[-1]),
                            "count": len(ix),
                        }
                        for name, ix in zip(
                            ("fit", "stop", "stack", "calibrate", "validate"), blocks
                        )
                    },
                )
            )
        write_parquet(y, folder / f"labels_{h}.parquet")
    paths = ["inputs.parquet"] + [f"labels_{h}.parquet" for h in folds]
    r = Path(root) / f"{asset}.json"
    manifest = {
        "schema": "sentinel/1",
        "asset": asset,
        "source": digest(raw),
        "economic_sha256": signature(db),
        "reaction_sha256": digest(r) if r.exists() else None,
        "base_minutes": tf,
        "delay": cfg["delay"],
        "reserve_from": STOP,
        "rows": len(df),
        "modes": modes,
        "folds": folds,
        "unsupported": unsupported,
        "parameters": [25000, 20000000],
        "observed": macro.count().to_dict(),
        "files": {p: digest(folder / p) for p in paths},
    }
    if "start" in meta:
        manifest.update(snapshot=str(base), minute=meta["minute_sha256"])
    write_json(manifest, folder / "manifest.json")
    print(
        asset,
        len(df),
        "decisions",
        len(tech),
        "technical",
        len(s),
        "macro incl. masks",
        flush=True,
    )
    return manifest


def load(folder, mode, horizon, fold):
    folder = Path(folder)
    m = json.loads((folder / "manifest.json").read_text())
    if m["schema"] != "sentinel/1":
        raise ValueError("schema")
    if str(horizon) in m["unsupported"]:
        raise ValueError(m["unsupported"][str(horizon)])
    xfile, yfile = "inputs.parquet", f"labels_{horizon}.parquet"
    for name in [xfile, yfile]:
        if digest(folder / name) != m["files"][name]:
            raise ValueError("file digest changed")
    x = pd.read_parquet(folder / xfile, columns=m["modes"][mode])
    y = pd.read_parquet(folder / yfile)
    if not y.index.equals(x.index):
        raise ValueError("misalignment")
    period = m["folds"][str(horizon)][fold]
    blocks = split(y, period["start"], period["end"])
    return x.fillna(0).to_numpy(dtype=np.float32), y, blocks


def smoke(root, asset):
    """Fixed 2024 development slice. Exercise every view, without scoring validation labels."""
    from sklearn.linear_model import Ridge
    from sklearn.preprocessing import StandardScaler

    folder = Path(root) / "training" / asset
    for mode in ("technical", "sentinel", "combined"):
        x, y, blocks = load(folder, mode, 4, 0)
        train, check = (
            blocks[0][np.linspace(0, len(blocks[0]) - 1, 4096, dtype=int)],
            blocks[1][:256],
        )
        if (
            not y.target_end.iloc[train].max() < y.index[check[0]]
            or y.index[check[-1]].year != 2024
        ):
            raise ValueError("smoke boundary")
        if (
            mode != "technical"
            and not np.std(
                pd.read_parquet(folder / "inputs.parquet", columns=["s_CPI_last"])
                .iloc[train, 0]
                .dropna()
            )
            > 0
        ):
            raise ValueError("no CPI variation")
        scaler = StandardScaler().fit(x[train])
        model = Ridge(alpha=100.0).fit(
            scaler.transform(x[train]), y.target_return.iloc[train] * 1e4
        )
        pred = model.predict(scaler.transform(x[check]))
        if not np.isfinite(pred).all():
            raise ValueError("nonfinite prediction")
        truth = y.target_return.iloc[check].to_numpy() * 1e4
        print(
            asset,
            mode,
            len(train),
            len(check),
            str(y.index[check[0]]),
            str(y.index[check[-1]]),
            "MAE bp",
            round(np.mean(abs(pred - truth)), 4),
            "zero",
            round(np.mean(abs(truth)), 4),
        )

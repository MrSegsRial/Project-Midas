"""Reconstruct bounded historical windows and test optional FP16 storage off-line."""

import argparse, json, shutil, tempfile, time
from pathlib import Path
import numpy as np
from infer import Bundle


def rebuild(job, root):
    import pandas as pd
    from market import digest
    from atlas import OHLCV, inputs
    from lab import verify

    verify(job)
    spec = json.loads((job / "spec.json").read_text())
    c = spec["config"]
    model = Bundle(job / "bundle")
    manifest = root / c["asset"] / "manifest.json"
    if digest(manifest) != spec["data"]:
        raise ValueError("dataset version")
    m = json.loads(manifest.read_text())
    pred = job / "predictions.parquet"
    if (
        digest(pred)
        != json.loads((job / "hashes.json").read_text())["predictions.parquet"]
    ):
        raise ValueError("prediction version")
    pred = pd.read_parquet(pred)
    f = manifest.parent / "inputs.parquet"
    if digest(f) != m["files"][f.name]:
        raise ValueError("feature version")
    x = pd.read_parquet(f, columns=m["modes"][c["mode"]]).fillna(0)
    if c.get("atlas") or c.get("cross"):
        snap = Path(m.get("snapshot", "snapshots/walk/" + c["asset"])) / "frame.parquet"
        if digest(snap) != m["source"]:
            raise ValueError("candle version")
        expected = c["atlas_key"]
        atlas = inputs(
            pd.read_parquet(snap, columns=OHLCV).reindex(x.index), c, m["source"]
        )
        if c["atlas_key"] != expected:
            raise ValueError("ATLAS version")
        x = pd.concat([x, atlas.fillna(0), atlas.isna().add_suffix("_missing")], axis=1)
    if list(x) != model.meta["features"]:
        raise ValueError("schema mismatch")
    rows = []
    for i in np.linspace(0, len(pred) - 1, 24, dtype=int):
        j = x.index.get_loc(pred.index[i])
        window = x.iloc[j + 1 - c["seq"] : j + 1]
        rows.append(
            (window.to_numpy("float32"), window.index.asi8 // 10**9, pred.iloc[i])
        )
    return rows, model


def check(b, rows):
    error = 0
    for window, times, ref in rows:
        p = b.named(b.meta["features"], window, times, b.meta["schema"])
        for name, v in p.items():
            truth = np.array([ref[name + "_" + str(k)] for k in range(3)])
            error = max(error, float(np.max(np.abs(v - truth))))
            if (
                not np.isfinite(v).all()
                or v.argmax() != truth.argmax()
                or (v.max() >= b.meta["confidence"])
                != (truth.max() >= b.meta["confidence"])
            ):
                raise ValueError("nonfinite or changed decision")
    if error > 2e-5:
        raise ValueError(f"probability error {error} exceeds 2e-5")
    return error


def run(job, root, compact):
    start = time.perf_counter()
    rows, model = rebuild(job, root)
    print("Feature reconstruction and loading seconds", time.perf_counter() - start)
    print("Portable max error", check(model, rows))
    print("Total seconds", time.perf_counter() - start)
    if compact:
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "candidate"
            shutil.copytree(job / "bundle", p)
            w = {
                k: v.astype("float16") if k.startswith(("ORACLE.", "PROPHET.")) else v
                for k, v in model.weights.items()
            }
            np.savez_compressed(p / "weights.npz", **w)
            print("Storage candidate max error", check(Bundle(p), rows))
            shutil.copytree(p, job / "experimental-fp16")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    p.add_argument("--root", type=Path, default=Path("runs/sentinel/training"))
    p.add_argument("--compact", action="store_true")
    a = p.parse_args()
    run(a.job, a.root, a.compact)

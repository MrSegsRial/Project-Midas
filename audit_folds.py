"""Inspect RAR5 data members using libarchive-c, no extraction to member paths."""

import io, re, sys, zipfile, json
from pathlib import Path
import numpy as np
import pandas as pd
from audit_insight import audit


def convert(paths, target):
    import libarchive

    with zipfile.ZipFile(target, "w") as z:
        for name in paths:
            with libarchive.file_reader(str(name)) as a:
                for f in a:
                    if (
                        re.fullmatch(
                            r"4-BTCUSDT-(?:combined|technical)-[a-f0-9]+/(?:spec\.json|done\.json|hashes\.json|report\.json|predictions\.parquet|bundle/model\.json|bundle/weights\.npz)",
                            f.pathname,
                        )
                        and 0 < f.size < 8 * 1024**2
                    ):
                        data = b"".join(f.get_blocks())
                        if len(data) != f.size:
                            raise ValueError("size mismatch")
                        z.writestr(f.pathname, data)


def pooled(path):
    import pyarrow.parquet as pq
    import hashlib

    audit(path)
    with zipfile.ZipFile(path) as z:
        for mode in ["technical", "combined", "sentinel"]:
            parts = []
            for fn in z.namelist():
                if (
                    not fn.endswith("/predictions.parquet")
                    or "-" + mode + "-" not in fn
                ):
                    continue
                base = fn.rsplit("/", 1)[0] + "/"
                c = json.loads(z.read(base + "spec.json"))["config"]
                assert (
                    c["confidence"] == 0.55
                    and sum(c["costs_bps"]["BTCUSDT"].values()) == 22
                )
                f = (
                    pq.ParquetFile(io.BytesIO(z.read(fn)))
                    .read()
                    .to_pandas(ignore_metadata=True)
                    .set_index("time")
                )
                parts.append(f)
                if base + "bundle/weights.npz" in z.namelist():
                    blob = z.read(base + "bundle/weights.npz")
                    assert (
                        hashlib.sha256(blob).hexdigest()
                        == json.loads(z.read(base + "hashes.json"))[
                            "bundle/weights.npz"
                        ]
                    )
                    with np.load(io.BytesIO(blob), allow_pickle=False) as w:
                        print(
                            "stack",
                            mode,
                            c["fold"],
                            "BUY minus SELL coefficients",
                            (w["coef"][2] - w["coef"][0]).round(3),
                            "intercept",
                            round(w["intercept"][2] - w["intercept"][0], 3),
                        )
            if not parts:
                continue
            f = pd.concat(parts).sort_index()
            assert f.index.is_unique
            y = f.y.to_numpy()
            print("pooled", mode, len(f), np.bincount(y), "WAIT", np.mean(y == 1))
            for name in ["SCOUT", "ORACLE", "PROPHET", "MIDAS", "Average", "Weighted"]:
                p = f[[name + "_" + str(j) for j in range(3)]].to_numpy()
                a = p.argmax(1)
                ok = p.max(1) >= 0.55
                cm = np.bincount(3 * y + a, minlength=9).reshape(3, 3)
                rec = cm.diagonal() / cm.sum(1)
                free = f.index[0]
                rows = []
                for i in np.flatnonzero(ok & (a == 2)):
                    if f.index[i] >= free:
                        rows.append(i)
                        free = f.target_end.iloc[i]
                t = f.iloc[rows]
                gross = t.exit_price / t.entry_price - 1
                net = gross - 0.0022
                day = (net + 1).groupby(t.target_end.dt.date).prod()
                days = pd.date_range(
                    f.index[0].normalize(), f.index[-1].normalize()
                ).date
                daily = day.reindex(days, fill_value=1.0).to_numpy()
                starts = np.random.default_rng(42).integers(
                    0, len(days), (4000, (len(days) + 6) // 7)
                )
                idx = ((starts[:, :, None] + np.arange(7)) % len(days)).reshape(
                    4000, -1
                )[:, : len(days)]
                ci = np.percentile(daily[idx].prod(axis=1) - 1, [2.5, 97.5])
                print("weekly bootstrap", mode, name, ci)
                print(
                    "summary",
                    name,
                    np.round([(a == y).mean(), rec.mean(), rec[0]], 5),
                    cm.sum(0),
                    np.bincount(a[ok], minlength=3),
                    len(net),
                    np.round(
                        [
                            (net > 0).mean() if len(net) else np.nan,
                            (gross + 1).prod() - 1,
                            (net + 1).prod() - 1,
                            (net + 1 - 0.0022).prod() - 1,
                            (1 + net.sort_values().iloc[:-1]).prod() - 1,
                            day.sort_values().iloc[:-1].prod() - 1,
                        ],
                        5,
                    ),
                    len(day),
                    "trades per Q",
                    t.groupby(t.index.quarter).size().to_dict(),
                )


if __name__ == "__main__":
    paths = [Path(p) for p in sys.argv[1:]]
    if len(paths) == 1 and paths[0].suffix == ".zip":
        pooled(paths[0])
    else:
        buffer = io.BytesIO()
        convert(paths, buffer)
        pooled(buffer)

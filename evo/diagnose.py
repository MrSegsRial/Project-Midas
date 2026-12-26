"""Audit public development forecasts. No checkpoint deserialization."""

from pathlib import Path
import hashlib, io, json, zipfile
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.metrics import confusion_matrix, matthews_corrcoef, f1_score
from evaluation import metrics
from market import digest, write_json
from risk import probabilities

ARCHIVES = [
    "4083ce1cc89dbd9c7adbab489c63ec39ac1d50e412a067312c07465fa081fa60",
    "a32d58eb14c9fe5ab7f1333ce0feb982d8b66923d9e060ec0dbb4ad21d48beff",
]


def restore(folder, expected):
    p = folder / "INSIGHT_RESULTS.zip"
    if not p.exists():
        parts = sorted(folder.glob("INSIGHT_RESULTS.zip.part*"))
        if not parts:
            raise ValueError("missing archive parts")
        raw = b"".join(x.read_bytes() for x in parts)
        if hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("archive checksum")
        p.write_bytes(raw)
    if digest(p) != expected:
        raise ValueError("archive checksum")
    return p


def executions(f, a, spot=True):
    free = -1
    ids = []
    for i in np.flatnonzero(a):
        if (spot and a[i] < 0) or f.index.asi8[i] < free:
            continue
        free = f.target_end.array.asi8[i]
        ids.append(i)
    return np.array(ids, dtype=int)


def diagnostic(y, p, r):
    a = p.argmax(1)
    conf = p.max(1)
    ent = -(p * np.log(p.clip(1e-12))).sum(1)
    direct = a != 1
    return dict(
        **metrics(y, p),
        predicted=np.bincount(a, minlength=3).tolist(),
        confusion=confusion_matrix(y, a, labels=[0, 1, 2]).tolist(),
        mcc=float(matthews_corrcoef(y, a)),
        macro_f1=float(
            f1_score(y, a, labels=[0, 1, 2], average="macro", zero_division=0)
        ),
        entropy=float(ent.mean()),
        confidence=np.percentile(conf, [5, 50, 95, 100]).tolist(),
        probabilities=np.percentile(p, [5, 50, 95], axis=0).tolist(),
        directional_coverage=float(direct.mean()),
        directional_sign_accuracy=float((np.sign(r[direct]) == a[direct] - 1).mean())
        if direct.any()
        else None,
    )


def audit(f, p, cut=0.55):
    y = f.y.to_numpy()
    r = f.target_return.to_numpy()
    a = p.argmax(1)
    accept = p.max(1) >= cut
    act = (a - 1) * accept
    ids = executions(f, act)
    t = r[ids]
    net = t - 0.0022
    d = diagnostic(y, p, r)
    d.update(
        wait=int(((a == 1) & accept).sum()),
        abstain=int((~accept).sum()),
        rejected=int(((a != 1) & ~accept).sum()),
        accepted=np.bincount(a[accept], minlength=3).tolist(),
        blocked=int((act != 0).sum() - len(ids)),
        trades=len(ids),
        gross=float(np.prod(1 + t) - 1),
        net=float(np.prod(1 + net) - 1),
        double=float(np.prod(1 + t - 0.0044) - 1),
        without_best=float(np.prod(1 + np.sort(net)[:-1]) - 1),
        uncut=float(np.prod(1 + r[executions(f, a - 1)] - 0.0022) - 1),
    )
    return d


def groups(f, p, x):
    a = p.argmax(1) - 1
    conf = p.max(1)
    t = x.reindex(f.index)
    bars = pd.DataFrame(
        {
            "direction": a,
            "confidence": pd.cut(
                conf, [0, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 1], right=False
            ),
            "regime": f.regime,
            "UTC_hour": f.index.hour,
            "session": t.session_ny + 2 * t.session_london + 4 * t.session_tokyo,
            "volatility": pd.cut(t.t15_vol20, [0, 0.001, 0.002, 0.004, 1]),
            "trend": pd.cut(t.t15_adx14, [-1, 20, 40, 101]),
            "since_release_min": pd.cut(
                t.s_since_min.fillna(-1), [-2, 0, 60, 1440, 1e10]
            ),
            "agreement": sum(
                (probabilities(f, k).argmax(1) == a + 1).astype(int)
                for k in ("SCOUT", "ORACLE", "PROPHET")
            ),
            "hold_min": (f.target_end - f.entry_time).dt.total_seconds() / 60,
        },
        index=f.index,
    )
    r = f.target_return.to_numpy()
    used = executions(f, a * (conf >= 0.55))
    rows = []
    for key in bars:
        for value, idx in bars.groupby(
            key, observed=True, dropna=False
        ).indices.items():
            ids = idx[a[idx] != 0]
            trades = np.intersect1d(used, idx)
            gross = r[ids] * a[ids]
            rows.append(
                dict(
                    group=key,
                    value=str(value),
                    n=len(idx),
                    directional=len(ids),
                    correct_sign=int((gross > 0).sum()),
                    gross_bp=float(gross.mean() * 1e4) if len(ids) else None,
                    net_bp=float(gross.mean() * 1e4 - 22) if len(ids) else None,
                    trades=len(trades),
                    net=float(np.prod(1 + r[trades] - 0.0022) - 1),
                )
            )
    return rows


def run(root, dest=Path("runs/diagnosis")):
    root = Path(root)
    dest.mkdir(exist_ok=True, parents=True)
    seen = {}
    summary = {}
    quarter = []
    bins = []
    path = Path("runs/sentinel/training/BTCUSDT")
    x = pd.read_parquet(
        path / "inputs.parquet",
        columns=[
            "t15_vol20",
            "t15_adx14",
            "s_since_min",
            "session_ny",
            "session_london",
            "session_tokyo",
        ],
    )
    for expected in ARCHIVES:
        with zipfile.ZipFile(restore(root / expected[:8], expected)) as z:
            if z.testzip() is not None:
                raise ValueError("CRC")
            for file in z.namelist():
                if not file.endswith("/predictions.parquet"):
                    continue
                prefix = file.split("/")[0] + "/"
                read = lambda k: json.loads(z.read(prefix + k + ".json"))
                s = read("spec")
                c = s["config"]
                if (
                    s["data"] != digest(path / "manifest.json")
                    or c["confidence"] != 0.55
                    or sum(c["costs_bps"]["BTCUSDT"].values()) != 22
                ):
                    raise ValueError("baseline changed")
                key = c["experiment"] + "-Q" + str(1 + c["fold"])
                blob = z.read(file)
                sha = hashlib.sha256(blob).hexdigest()
                if (
                    sha != read("hashes")["predictions.parquet"]
                    or seen.get(key, sha) != sha
                ):
                    raise ValueError("prediction mismatch")
                if key in seen:
                    continue
                seen[key] = sha
                f = (
                    pq.ParquetFile(io.BytesIO(blob))
                    .read()
                    .to_pandas(ignore_metadata=True)
                    .set_index("time")
                )
                if (
                    f.target_end.max().year > 2025
                    or not f.index.is_unique
                    or not f.index.is_monotonic_increasing
                ):
                    raise ValueError("dates")
                r = f.exit_price / f.entry_price - 1
                np.testing.assert_allclose(r, f.target_return)
                np.testing.assert_array_equal(
                    np.select([r < -0.0022, r > 0.0022], [0, 2], 1), f.y
                )
                done = read("done")
                report = read("report")
                info = summary[key] = dict(
                    sha=sha,
                    blocks=done["blocks"],
                    temperature=done["temperatures"],
                    seconds=read("status")["elapsed_s"],
                    benchmark=done["benchmark"],
                    constant=len(report["constant_fit_features"]),
                    models={},
                )
                for name, rep in report["models"].items():
                    for raw in [False, True] if name + "_raw_0" in f else [False]:
                        p = probabilities(f, name, raw)
                        p /= p.sum(1, keepdims=True)
                        k = name + ("_raw" if raw else "")
                        d = info["models"][k] = audit(f, p)
                        if not raw:
                            np.testing.assert_allclose(
                                [d["accuracy"], d["net"], d["trades"]],
                                [
                                    rep["metrics"]["accuracy"],
                                    rep["simulation"]["net_return"],
                                    rep["simulation"]["trades"],
                                ],
                                atol=1e-8,
                            )
                        if name in ["SCOUT", "MIDAS", "PROPHET", "ORACLE"]:
                            bins.extend(
                                dict(run=key, model=k, **row) for row in groups(f, p, x)
                            )
                if c["experiment"] == "2-64":
                    quarter.append(f)
                d = info["models"]["MIDAS"]
                print(
                    key,
                    round(d["accuracy"], 5),
                    d["accepted"],
                    d["rejected"],
                    d["trades"],
                    round(d["net"], 5),
                )
    f = pd.concat(quarter).sort_index()
    if len(summary) != 11 or len(f) != 35019 or not f.index.is_unique:
        raise ValueError("missing runs")
    for name in ["MIDAS", "ORACLE", "SCOUT", "PROPHET", "Average", "Weighted"]:
        p = probabilities(f, name)
        d = audit(f, p / p.sum(1, keepdims=True))
        print(
            name,
            {
                k: d[k]
                for k in (
                    "accuracy",
                    "balanced_accuracy",
                    "predicted",
                    "accepted",
                    "gross",
                    "net",
                    "double",
                    "without_best",
                    "uncut",
                    "mcc",
                )
            },
        )
        summary["annual_" + name] = d
    write_json(summary, dest / "experiments.json")
    pd.DataFrame(bins).to_csv(dest / "breakdowns.csv", index=False)
    return summary

"""Cheap, prespecified linear history control on common 2025 timestamps."""

import json, zipfile, io, argparse
from evo.diagnose import ARCHIVES, restore
from evolution import holm
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from evo.data import load
from evo.diagnose import diagnostic
from evo.evaluate import bootstrap
from chronos import save


def main():
    par = argparse.ArgumentParser()
    par.add_argument("--results", type=Path)
    opt = par.parse_args()
    forecasts = {}
    if opt.results:
        key = ARCHIVES[-1]
        with zipfile.ZipFile(restore(opt.results / key[:8], key)) as z:
            for name in z.namelist():
                if name.endswith("/predictions.parquet"):
                    c = json.loads(
                        z.read(name.replace("predictions.parquet", "spec.json"))
                    )["config"]
                    if c["experiment"] == "2-64":
                        forecasts[c["fold"]] = pd.read_parquet(
                            io.BytesIO(z.read(name)),
                            columns=["y", "MIDAS_0", "MIDAS_1", "MIDAS_2"],
                        )
    annual = []
    names = [
        "t15_" + s
        for s in ("ret", "range", "body", "atr14", "rsi14", "macd", "vol20", "roc10")
    ]
    reports = []
    for fold in range(4):
        cfg = dict(
            json.loads(Path("evolution.json").read_text())["defaults"],
            data="runs/expanded/training",
            mode="technical",
            fold=fold,
            smoke=False,
        )
        x, t, y, b, _, blocks, _, _, d = load(cfg)
        x = (
            pd.read_parquet(Path(cfg["data"]) / "BTCUSDT/inputs.parquet", columns=names)
            .loc[b.index]
            .to_numpy()
        )
        start = pd.Timestamp("2024-10-01", tz="UTC") + pd.DateOffset(months=fold * 3)
        fit, val, *_, test = blocks
        labels = t["class"].fillna(1).to_numpy(int)
        hit = pd.DataFrame({"WAIT": labels[test] == 1}, index=b.index[test])
        if opt.results:
            old = forecasts[fold]
            np.testing.assert_array_equal(old.index, b.index[test])
            np.testing.assert_array_equal(old.y, labels[test])
            hit["v06"] = old.iloc[:, 1:].to_numpy().argmax(1) == labels[test]
        report = dict(
            fold=fold,
            blocks=d["blocks"],
            source=d["source"],
            features=names,
            wait=float((labels[test] == 1).mean()),
            windows={},
        )
        for months in (3, 6, 12, 24, 36, 60, 0):
            ix = (
                fit[b.index[fit] >= start - pd.DateOffset(months=months)]
                if months
                else fit
            )
            scale = StandardScaler().fit(x[ix])
            clf = LogisticRegression(C=0.01, max_iter=500).fit(
                scale.transform(x[ix]), labels[ix]
            )
            row = dict(n=len(ix), first=str(b.index[ix[0]]))
            for tag, ids in [("validation", val), ("development", test)]:
                p = clf.predict_proba(scale.transform(x[ids]))
                row[tag] = diagnostic(labels[ids], p, y.target_return.to_numpy()[ids])
                diff = (p.argmax(1) == labels[ids]).astype(int) - (
                    labels[ids] == 1
                ).astype(int)
                row[tag]["paired_interval"] = bootstrap(b.index[ids], diff, 42)
            hit[str(months)] = p.argmax(1) == labels[test]
            report["windows"][str(months)] = row
            print(
                fold,
                months,
                len(ix),
                report["wait"],
                row["development"]["accuracy"],
                row["development"]["directional_sign_accuracy"],
                flush=True,
            )
        annual.append(hit)
        reports.append(report)
    import itertools

    hit = pd.concat(annual).astype(int)
    comparisons = {}
    for a, b in itertools.product(
        hit.columns, ["WAIT", "v06"] if opt.results else ["WAIT"]
    ):
        if a == b or a == "WAIT":
            continue
        delta = (hit[a] - hit[b]).to_numpy()
        comparisons[a + " vs " + b] = dict(
            delta=float(delta.mean()),
            ci=bootstrap(hit.index, delta, 42, 5000),
            p=bootstrap(hit.index, delta, 42, 5000, True),
        )
    adjusted = holm({k: v["p"] for k, v in comparisons.items()})
    for k, v in comparisons.items():
        v["holm"] = adjusted[k]
    save(Path("evidence/window_pairs.json"), comparisons)
    save(Path("evidence/window_probe.json"), reports)


if __name__ == "__main__":
    main()

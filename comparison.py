"""Pool nonoverlapping forward predictions, export a self-contained comparison."""

import itertools
import json
from pathlib import Path

import pandas as pd

from market import digest, write_json
from risk import evaluate
from study import load, signature


def render(report, dest):
    template = (
        Path(__file__).with_name("comparison.template").read_text(encoding="utf-8")
    )
    payload = json.dumps(report, allow_nan=False, separators=(",", ":")).replace(
        "<", r"\u003c"
    )
    dest.write_text(template.replace("/*DATA*/", payload), encoding="utf-8")


def compare(c, root, snaps, trial):
    if json.loads((root / "success.json").read_text())["config"] != signature(c):
        raise ValueError("Use the same configuration as training")
    spec = json.loads((root / "spec.json").read_text())
    report = {"config": c, "hardware": spec["hardware"], "trial": trial, "assets": {}}
    rows = []
    trades = []
    edges = c["trial"] if trial else c["boundaries"]
    for asset in c["assets"]:
        _, minute, meta = load(c, asset, edges[-1], snaps / asset)
        if meta["frame_sha256"] != spec["data"][asset]:
            raise ValueError("Snapshot differs from training")
        preds = []
        folds = []
        for left, right in itertools.pairwise(edges):
            folder = root / asset / left
            for item, sha in json.loads((folder / "hashes.json").read_text()).items():
                if digest(folder / item) != sha:
                    raise ValueError(f"Unverified output in {folder}")
            f = json.loads((folder / "done.json").read_text())
            folds.append(f)
            frame = pd.read_parquet(folder / "predictions.parquet")
            if (
                len(frame) != f["blocks"]["test"]["rows"]
                or str(frame.index[0]) != f["blocks"]["test"]["first"]
            ):
                raise ValueError("Prediction partition mismatch")
            preds.append(frame)
        pooled = pd.concat(preds)
        slices = {"All": pooled}
        if not trial:
            slices.update(dict(zip(edges, preds)))
        groups = {}
        for k, frame in slices.items():
            summary = evaluate(frame, minute, c, asset)
            groups[k] = summary
            for n, item in summary["models"].items():
                rows.append(
                    dict(
                        asset=asset,
                        period=k,
                        model=n,
                        samples=len(frame),
                        accuracy=item["metrics"]["accuracy"],
                        majority=summary["majority"],
                        balanced=item["metrics"]["balanced_accuracy"],
                        log_loss=item["metrics"]["log_loss"],
                        raw_ece=item["uncalibrated"]["ece_10"],
                        ece=item["metrics"]["ece_10"],
                        brier=item["metrics"]["brier"],
                        coverage=item["coverage"],
                        abstained=item["abstained"],
                        **item["simulation"],
                        **item["cost_stress"],
                        unfiltered_net=item["unfiltered"]["net_return"],
                    )
                )
                if k == "All":
                    trades.extend(
                        [dict(asset=asset, model=n, **r) for r in item["ledger"]]
                    )
        report["assets"][asset] = {
            "groups": groups,
            "folds": folds,
            "minute_rows": meta["rows"],
            "missing": sum(i["missing_in_session"] for i in meta["parts"]),
        }
    df = pd.DataFrame(rows)
    df.to_csv(root / "comparison.csv", index=False)
    pd.DataFrame(
        trades,
        columns=[
            "asset",
            "model",
            "decision",
            "entry",
            "exit",
            "side",
            "price",
            "exit_price",
            "gross",
            "net",
            "equity",
            "mae",
            "drawdown",
            "regime",
        ],
    ).to_csv(root / "trades.csv", index=False)
    write_json(report, root / "comparison.json")
    print(
        df.loc[
            df.period == "All",
            [
                "asset",
                "model",
                "accuracy",
                "coverage",
                "trades",
                "net_return",
                "max_drawdown",
            ],
        ].to_string(index=False)
    )
    render(report, root / "comparison.html")
    print("Report", root / "comparison.html")

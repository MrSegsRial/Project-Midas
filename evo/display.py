"""Bounded data for a read-only browser. Import pandas only on training machines."""

import json
from pathlib import Path


def replay(job, b, pred, ledger, c):
    import pandas as pd
    import atlas
    from market import write_json

    end = pred.index[-1]
    bar = b.loc[:end].tail(16000)
    frames = {}
    for tf in sorted(set([c["base"]] + c["frames"])):
        if tf < c["base"] or tf % c["base"]:
            continue
        v = atlas.aggregate(bar, c["base"], tf)
        if len(v) < 15:
            continue
        v = v.tail(1000)
        x = atlas.compute(v, ["structure", "zones", "liquidity", "trend"], base=tf)
        names = [
            "structure_i_high",
            "structure_i_low",
            "structure_i_bos",
            "structure_i_choch",
            "zones_high_level",
            "zones_low_level",
            "zones_high_width",
            "liquidity_high_sweep",
            "liquidity_low_sweep",
            "trend_line",
        ]
        table = v.join(x[["a_" + k for k in names]]).tail(512).copy()
        table.insert(0, "stamp", table.index.asi8 // 10**9)
        frames[tf] = json.loads(table.to_json(orient="values"))
    fields = [
        "gross_estimate",
        "long_net",
        "cost",
        "actual",
        "regime",
        "vote_spread",
        "entropy",
        "ood",
        "q10",
        "q90",
        "threshold",
        "decision",
        "context_economic",
        "context_htf",
        "context_quality",
        "context_high",
        "target_end",
    ] + [k for k in pred if k.startswith(("SCOUT_", "ORACLE_", "PROPHET_", "MIDAS_"))]
    table = pred[fields].tail(512).copy()
    table["target_end"] = table.target_end.array.asi8 // 10**9
    table.index = table.index.asi8 // 10**9
    trades = {
        k: [
            [
                int(pd.Timestamp(r["entry"]).timestamp()),
                int(pd.Timestamp(r["exit"]).timestamp()),
                r["side"],
            ]
            for r in v
            if pd.Timestamp(r["exit"]) >= pred.index[-min(512, len(pred))]
        ]
        for k, v in ledger.items()
        if k in ("MIDAS", "ORACLE", "Value", "Dynamic", "PROPHET", "SCOUT")
    }
    write_json(
        dict(
            asset=c["asset"],
            base=c["base"],
            frames=frames,
            pred=json.loads(table.to_json(orient="index")),
            trades=trades,
        ),
        job / "replay.json",
    )

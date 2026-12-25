"""A self-contained HTML report. No external scripts or network requests."""

import json
from pathlib import Path

import pandas as pd


def render(df, o, s, out, model, curve):
    base = s["base"]
    tail = o.tail(2000)
    data = df.loc[tail.index]
    p = f"t{base}_"
    series = pd.DataFrame(
        {
            "t": tail.index.as_unit("ms").asi8,
            "o": tail.open,
            "h": tail.high,
            "l": tail.low,
            "c": tail.close,
            "ema": tail.close / (1 + data[p + "ema20"]),
            "support": tail.close / (1 + data[p + "support_dist"]),
            "resistance": tail.close / (1 + data[p + "resistance_dist"]),
            "rsi": data[p + "rsi14"],
            "signal": tail.executed,
        }
    )
    trends = {
        k.split("_")[0][1:]: int(data[k].iloc[-1]) for k in data if k.endswith("_trend")
    }
    last = o.iloc[-1]
    scores = {
        k: [float(last[k + "_" + label]) for label in ["sell", "wait", "buy"]]
        for k in s["metrics"]
    }
    payload = {
        "report": s,
        "model": model,
        "signal": int(last.signal),
        "trends": trends,
        "scores": scores,
        "candles": json.loads(series.to_json(orient="records", double_precision=10)),
        "curve": json.loads(
            curve[["equity", "drawdown"]]
            .reset_index(drop=True)
            .to_json(orient="values")
        ),
    }
    template = Path(__file__).with_name("dashboard.html").read_text(encoding="utf-8")
    (out / "dashboard.html").write_text(
        template.replace(
            "__DATA__", json.dumps(payload, allow_nan=False).replace("<", r"\u003c")
        ),
        encoding="utf-8",
    )

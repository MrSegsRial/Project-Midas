"""Read completed one-minute candles, construct a causal window and run a portable fold."""

import argparse
from pathlib import Path

import pandas as pd

from features import bars
from infer import Bundle
from market import clean, partitions, utc, write_json
from study import make_frame


def replay(bundle, when, source):
    meta = bundle.meta
    cutoff = utc(when)
    frames = list(
        dict.fromkeys(
            int(key.split("_")[0][1:])
            for key in meta["features"]
            if key.startswith("t") and key.split("_")[0][1:].isdigit()
        )
    )
    tables = {k: [] for k in frames}
    seen = False
    for raw in source:
        # Only minute opens strictly before as-of can have closed.
        raw = raw[raw.index < cutoff]
        if raw.empty:
            continue
        seen = True
        for tf, items in tables.items():
            items.append(bars(raw, tf))
    if not seen:
        raise ValueError("No observed history before the requested close")
    c = {**meta, "frames": frames}
    df = make_frame(c, meta["asset"], {k: pd.concat(v) for k, v in tables.items()})
    if cutoff not in df.index or not df.at[cutoff, "ready"]:
        raise ValueError(
            "Missing or incomplete close, sequence gap, or EMA warm-up too short"
        )
    return df.loc[:cutoff, meta["features"]].tail(meta["seq"]).to_numpy("float32")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("bundle", type=Path)
    p.add_argument(
        "--csv", type=Path, help="Optional one-minute CSV instead of data/raw"
    )
    p.add_argument("--at", help="UTC close timestamp. Default is the bundled example.")
    p.add_argument("--save", type=Path)
    a = p.parse_args()
    model = Bundle(a.bundle)
    when = utc(a.at or model.meta["example_time"])
    if when < utc(model.meta["test"][0]):
        raise ValueError("This fold was fitted later than the requested date")
    if a.csv:
        src = [clean(pd.read_csv(a.csv, skip_blank_lines=False))]
    else:
        src = (raw for _, raw in partitions(model.meta["asset"], end=when))
    values = replay(model, when, src)
    if a.save:
        write_json(values.tolist(), a.save)
    print(model.meta["asset"], when, "historical simulation | SELL WAIT BUY")
    for name, p in model.predict(values).items():
        action = (
            model.meta["order"][p.argmax()]
            if p.max() >= model.meta["confidence"]
            else "ABSTAIN"
        )
        print(name, p.round(5), action)


if __name__ == "__main__":
    main()

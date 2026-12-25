"""Dependency-free SCOUT inference on one precomputed, closed historical feature vector."""

import argparse
import json
import math
import struct
import time
from pathlib import Path


def f32(value):
    return struct.unpack("f", struct.pack("f", value))[0]


def score(model, row):
    if set(row) != set(model["features"]):
        raise ValueError("Expected exactly the exported feature names")
    x = [f32(row[name]) for name in model["features"]]
    if not all(map(math.isfinite, x)):
        raise ValueError("All features must be finite")
    # The pinned SCOUT uses equal class priors and one tree per class per round.
    logits = [0.0, 0.0, 0.0]
    for i, tree in enumerate(model["trees"]):
        node = tree
        while isinstance(node, list):
            feature, threshold, left, right = node
            node = left if x[feature] < threshold else right
        logits[i % 3] += node
    e = [math.exp(v - max(logits)) for v in logits]
    return [v / sum(e) for v in e]


def export(booster, features, out, last, cutoff):
    def pack(node):
        if "leaf" in node:
            return f32(node["leaf"])
        children = {n["nodeid"]: n for n in node["children"]}
        return [
            int(node["split"][1:]),
            f32(node["split_condition"]),
            pack(children[node["yes"]]),
            pack(children[node["no"]]),
        ]

    trees = [pack(json.loads(t)) for t in booster.get_dump(dump_format="json")]
    model = {"features": features, "trees": trees, "cutoff": cutoff}
    (out / "scout-lite.json").write_text(json.dumps(model, separators=(",", ":")))
    (out / "historical-row.json").write_text(
        json.dumps(dict(zip(features, last.tolist())))
    )
    return model


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("run", type=Path)
    p.add_argument("--row", type=Path)
    p.add_argument("--repeat", type=int, default=100)
    a = p.parse_args()
    if a.repeat < 1:
        p.error("Use at least one repeat")
    model = json.loads((a.run / "scout-lite.json").read_text())
    row = json.loads((a.row or a.run / "historical-row.json").read_text())
    start = time.perf_counter()
    for _ in range(a.repeat):
        probs = score(model, row)
    ms = (time.perf_counter() - start) * 1000 / a.repeat
    print(
        "Offline SCOUT scores, no execution", dict(zip(["SELL", "WAIT", "BUY"], probs))
    )
    print(
        f"{ms:.3f} ms per precomputed row, excluding data preparation and file loading"
    )

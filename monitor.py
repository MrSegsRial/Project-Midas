"""Manual paper-only drift review of resolved predictions."""

import json
import argparse
from pathlib import Path
import numpy as np


def drift(job, window):
    if window < 2:
        raise ValueError("window")

    def rows(name):
        return [json.loads(x) for x in (job / name).read_text().splitlines()]

    spec = json.loads((job / "spec.json").read_text())["config"]
    if spec.get("vol_threshold"):
        raise ValueError("requires stored row-specific thresholds")
    cost = sum(spec["costs_bps"][spec["asset"]].values()) / 10000
    outcomes = {x["decision"]: x for x in rows("outcomes.jsonl")}
    points = {}
    for x in rows("paper.jsonl"):
        y = outcomes.get(x["decision"])
        if y and y["observed"] >= x["due"]:
            r = y["realized_return"]
            target = 2 if r > cost else 0 if r < -cost else 1
            p = x["scores"]["MIDAS"]
            points[x["decision"]] = [
                x["shift"],
                int(np.argmax(p) == target),
                -np.log(max(1e-12, p[target])),
            ]
    if len(points) < 2 * window:
        raise ValueError("not enough distinct resolved predictions")
    data = np.array([points[t] for t in sorted(points)[-2 * window :]])
    old, new = data[:window].mean(0), data[window:].mean(0)
    return {
        k: dict(previous=float(p), recent=float(q), change=float(q - p))
        for k, p, q in zip(["share_beyond_3sd", "accuracy", "log_loss"], old, new)
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("job", type=Path)
    p.add_argument("--window", type=int, default=96)
    a = p.parse_args()
    print(json.dumps(drift(a.job, a.window), indent=2))

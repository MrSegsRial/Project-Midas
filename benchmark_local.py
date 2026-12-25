"""Measure all four portable models using a single CPU thread, after one warmup."""

import json
import time
from pathlib import Path

import numpy as np

from infer import Bundle


def benchmark():
    for asset in ["BTCUSDT", "XAUUSD"]:
        root = Path("results/walk") / asset / "2025-10-01/bundle"
        model = Bundle(root)
        window = np.asarray(
            json.loads((root / "example.json").read_text()), dtype=np.float32
        )
        scores = model.predict(window)
        times = []
        for _ in range(300):
            start = time.perf_counter()
            model.predict(window)
            times.append(1e3 * (time.perf_counter() - start))
        size = sum(
            (root / name).stat().st_size
            for name in ["scout-lite.json", "model.json", "weights.npz"]
        )
        median, p95 = np.percentile(times, [50, 95])
        print(
            asset,
            size,
            "bytes",
            f"median {median:.3f} ms, p95 {p95:.3f} ms per complete four-model window",
        )
        print("Historical feature replay only. Scores in SELL WAIT BUY order.")
        for name, prob in scores.items():
            print(name, prob.round(5))


if __name__ == "__main__":
    benchmark()

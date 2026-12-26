"""Verify a completed Evolution export without importing training frameworks."""

from pathlib import Path
import argparse
from chronos import checked, ROOT, read
from evo.portable import Portable
import numpy as np


def verify(name):
    r = checked(name)
    job = ROOT / "jobs" / name
    spec = read(job / "spec.json")
    d = read(job / "dataset.json")
    if spec != r["settings"] or d["version"] != r["dataset_version"]:
        raise ValueError("identity")
    order = ("fit", "validation", "stack", "calibration", "policy", "test")
    from datetime import datetime, timedelta

    for left, right in zip(order, order[1:]):
        until = datetime.fromisoformat(d["blocks"][left]["last_target"])
        start = datetime.fromisoformat(d["blocks"][right]["first"])
        if until + timedelta(minutes=spec["base"] * spec["embargo"]) >= start:
            raise ValueError("split overlap")
    if datetime.fromisoformat(d["blocks"]["test"]["last_target"]).year >= 2026:
        raise ValueError("sealed outcome")
    model = Portable(job / "bundle")
    ex = read(job / "bundle/example.json")
    p, aux = model.predict(**ex)
    row = read(job / "replay.json")["pred"][str(ex["times"][-1])]
    for k, v in p.items():
        np.testing.assert_allclose(
            v, [row[f"{k}_{i}"] for i in range(3)], rtol=0, atol=2e-5
        )
        if not np.isclose(v.sum(), 1) or (v < 0).any():
            raise ValueError("probabilities")
    for k, tasks in aux.items():
        for t, v in tasks.items():
            np.testing.assert_allclose(v, row[f"{k}_{t}"], rtol=0, atol=2e-5)
    print(name, "verified")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", nargs="*")
    args = parser.parse_args()
    jobs = args.jobs or sorted(
        p.parent.name for p in (ROOT / "jobs").glob("*/receipt.json")
    )
    if not jobs:
        raise SystemExit("no completed jobs")
    for name in jobs:
        verify(name)

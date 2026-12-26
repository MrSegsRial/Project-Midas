"""MIDAS v0.3 training and replay launcher. No rental or billing operations."""

import argparse
import itertools
import json
import math
from pathlib import Path

from acquire import collect
from market import write_json
from study import config, load, prepare, signature, utc


def launch():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=["download", "prepare", "check", "trial", "walk", "report", "status"],
    )
    p.add_argument("--config", default="experiment.json")
    p.add_argument(
        "--trial",
        action="store_true",
        help="Use reduced trial snapshots for prepare, download or report",
    )
    p.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    p.add_argument("--minutes", default=60.0, type=float)
    p.add_argument("--jobs", default="runs")
    p.add_argument("--snapshots", default="snapshots")
    a = p.parse_args()
    if not math.isfinite(a.minutes) or a.minutes <= 0:
        p.error("Provide a positive number of minutes")
    c = config(a.config)
    trial = a.action == "trial" or (
        a.trial and a.action in ["prepare", "report", "download", "status"]
    )
    mode = "trial" if trial else "walk"
    end = c["trial"][1] if trial else c["boundaries"][-1]
    root = Path(a.jobs) / c["name"] / a.device / mode
    snaps = Path(a.snapshots) / mode
    if a.action == "status":
        print((root / "status.json").read_text())
        return
    if a.action == "report":
        from comparison import compare

        compare(c, root, snaps, trial)
        return
    if a.action in ["download", "prepare"]:
        for sym in c["assets"]:
            if a.action == "download":
                collect(sym, c["start"], end)
            else:
                prepare(c, sym, end, snaps / sym)
        return
    import os

    os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
    import torch

    from engine import Progress, hardware, run_fold

    torch.set_num_threads(2)
    hw = hardware(a.device)
    print(hw)
    if a.action == "check":
        return
    if not trial:
        path = root.parent / "trial" / "success.json"
        if not path.exists() or json.loads(path.read_text())["config"] != signature(c):
            raise RuntimeError(
                "Run the short real trial for this device and configuration first"
            )
    root.mkdir(parents=True, exist_ok=True)
    tracker = Progress(root, a.device, a.minutes)
    spec = {
        "config": c,
        "hardware": hw,
        "data": {
            s: json.loads((snaps / s / "manifest.json").read_text())["frame_sha256"]
            for s in c["assets"]
        },
    }
    meta = root / "spec.json"
    if meta.exists() and json.loads(meta.read_text()) != spec:
        raise ValueError("Settings or data changed. Use a new --jobs directory.")
    write_json(spec, meta)
    edges = c["trial"] if trial else c["boundaries"]
    tracker.schedule = {
        f"{sym}/{left}": max(1, (utc(left) - utc(c["start"])).days - 90)
        * (1 if sym == "BTCUSDT" else 0.4)
        for sym in c["assets"]
        for left in edges[:-1]
    }
    tracker.total = len(tracker.schedule)
    for sym in c["assets"]:
        df, minute, _info = load(c, sym, end, snaps / sym)
        del minute
        for left, right in itertools.pairwise(edges):
            tracker.begin(f"{sym}/{left}")
            run_fold(c, sym, df, left, right, root / sym / left, tracker, trial)
            tracker.finish()
    write_json(
        {"config": signature(c), "device": a.device, "mode": mode},
        root / "success.json",
    )
    tracker.event("ALL", "training complete")


if __name__ == "__main__":
    launch()

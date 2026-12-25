"""MIDAS 0.2 | Historical research and paper simulation only."""

import argparse
import glob
import json
import os
from pathlib import Path

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(key, "2")
from features import (
    TIMEFRAMES,
    bars,
    dataset,
    feats,
    prepare,
    save_prepared,
    simulate_data,
)
from market import ASSETS, clean, dates, download, import_files, verify_index

__all__ = [
    "bars",
    "clean",
    "dataset",
    "download",
    "feats",
    "main",
    "simulate_data",
    "verify_index",
]
CFG = json.loads(Path(__file__).with_name("config").joinpath("v0.2.json").read_text())


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)
    for cmd in ["download", "import", "prepare", "candles", "train"]:
        q = sub.add_parser(cmd)
        q.add_argument("asset", choices=ASSETS)
        if cmd == "import":
            q.add_argument("csv", nargs="+")
        if cmd in ["download", "prepare"]:
            for key in ["--start", "--end"]:
                q.add_argument(key, required=cmd == "download")
        if cmd == "prepare":
            for key in ["base", "horizon", "delay"]:
                q.add_argument("--" + key, type=int, default=CFG[key])
            q.add_argument("--max-rows", type=int, default=CFG["max_base_rows"])
            q.add_argument("--frames", nargs="+", type=int)
        if cmd == "train":
            q.add_argument("--epochs", type=int, default=8)
            q.add_argument("--cpu", action="store_true")
            q.add_argument("--baseline-only", action="store_true")
            q.add_argument("--cost-bps", type=float)
            q.add_argument("--max-hours", type=float, default=3)
            q.add_argument("--resume")
    sub.add_parser("demo")
    smoke = sub.add_parser("smoke")
    smoke.add_argument("--full", action="store_true")
    smoke.add_argument("--cuda", action="store_true")
    a = p.parse_args()
    if a.cmd == "download":
        download(a.asset, a.start, a.end)
    elif a.cmd == "import":
        import_files(a.asset, [item for pat in a.csv for item in glob.glob(pat)])
    elif a.cmd == "candles":
        prepare(a.asset, None, None, 5, 1, TIMEFRAMES, 1, None, True)
    elif a.cmd == "prepare":
        if a.start or a.end:
            if not (a.start and a.end):
                p.error("Provide both --start and --end")
            dates(a.start, a.end)
        frames = a.frames or sorted(
            set([a.base] + [k for k in CFG["frames"] if k >= a.base])
        )
        prepare(a.asset, a.start, a.end, a.base, a.horizon, frames, a.delay, a.max_rows)
    else:
        from train import train

        if a.cmd == "train":
            cost = CFG["cost_bps"][a.asset] if a.cost_bps is None else a.cost_bps
            return train(
                a.asset,
                a.epochs,
                a.cpu,
                a.baseline_only,
                cost,
                a.max_hours,
                CFG,
                a.resume,
            )
        if a.cmd == "demo":
            d = CFG["cpu_demo"]
            download(**d)
            prepare(
                **d,
                base=CFG["base"],
                horizon=CFG["horizon"],
                frames=CFG["frames"],
                delay=CFG["delay"],
                limit=CFG["max_base_rows"],
            )
            return train(d["asset"], 1, True, True, CFG["cost_bps"][d["asset"]], 1, CFG)
        frames = [15, 30, 60, 240]
        df = dataset(simulate_data(65), 15, 4, frames)
        save_prepared("SYNTHETIC_TEST", df, 15, 4, frames, 1, ["generated seed 42"])
        return train(
            "SYNTHETIC_TEST", 1, not a.cuda, not (a.full or a.cuda), 12, 1, CFG
        )


if __name__ == "__main__":
    main()

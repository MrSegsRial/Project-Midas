"""Reproducible bounded CPU comparison of replay and two transfer modes."""

import argparse
from chronos import read, save, checked, ROOT
from evolution import tasks, queue_run, QUEUE, estimate
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument("parent", help="Completed Q1 Stage 0 CPU job id")
    a = p.parse_args()
    opt = checked(a.parent)["settings"]
    if opt["fold"] or opt["device"] != "cpu" or not opt["smoke"]:
        raise ValueError("expected first fold CPU smoke parent")
    cfg = read(Path("evolution.json"))
    cfg["cpu"] = True
    cfg["stages"]["9"] = {
        k: dict(
            fold=1,
            months=3,
            replay=128,
            transfer=k,
            parent=a.parent if k != "full" else None,
        )
        for k in ("full", "warm", "fine")
    }
    state = dict(cpu=True, jobs=tasks(cfg, [9, 10]))
    print(estimate(state["jobs"], cfg))
    if QUEUE.exists():
        prior = read(QUEUE)
        if any(t["state"] not in ("done", "eliminated") for t in prior["jobs"]):
            raise ValueError("finish current queue first")
        from hashlib import sha256

        save(
            ROOT / "queues" / (sha256(QUEUE.read_bytes()).hexdigest() + ".json"), prior
        )
    save(QUEUE, state)
    queue_run(state, cfg)


if __name__ == "__main__":
    main()

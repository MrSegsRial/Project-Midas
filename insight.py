"""Progressive research runner. No cloud or account API."""

import argparse, json, os, time, zipfile, sqlite3
from pathlib import Path
from contextlib import contextmanager

os.environ["NVIDIA_TF32_OVERRIDE"] = "0"


def budget(cfg, used, cpu):
    rate = 0 if cpu else cfg["hourly_usd"]
    if not cpu and (
        rate is None
        or not 0 <= rate < 100
        or (rate == 0 and cfg.get("free_compute") is not True)
    ):
        raise ValueError(
            "Set hourly_usd once in insight.json to the actual all-in rate"
        )
    spent = 0 if cpu else used + cfg["prior_usd"]
    total = cfg["budget_usd"]
    if (
        not 0 <= spent < total <= 10
        or not 0 < cfg["minutes"] < 10000
        or cfg["prior_usd"] < 0
    ):
        raise ValueError("budget exhausted or invalid")
    return (
        rate,
        spent,
        min(cfg["minutes"], 60 * (total - spent) / rate if rate else cfg["minutes"]),
    )


@contextmanager
def reserve(root, cfg, cpu):
    root.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(root / "budget.lock", timeout=0)
    ledger = root / "compute.json"
    try:
        db.execute("BEGIN EXCLUSIVE")
        from market import write_json

        entries = json.loads(ledger.read_text()) if ledger.exists() else []
        rate, spent, minutes = budget(cfg, sum(x["usd"] for x in entries), cpu)
        row = dict(
            utc=time.time(), usd=minutes * rate / 60, rate=rate, status="reserved"
        )
        entries.append(row)
        write_json(entries, ledger)
        start = time.monotonic()
        try:
            yield rate, spent, minutes
        finally:
            row.update(
                usd=(time.monotonic() - start) * rate / 3600,
                status="estimated",
                seconds=time.monotonic() - start,
            )
            write_json(entries, ledger)
            print(
                "Active estimate USD",
                round(sum(x["usd"] for x in entries) + cfg["prior_usd"], 5),
                "Provider billing continues independently.",
            )
    finally:
        db.close()


def collect():
    root = Path("runs/lab")
    from engine import seal
    from market import digest
    from lab import listing

    completed = []
    with zipfile.ZipFile(
        "INSIGHT_RESULTS.zip", "w", compression=zipfile.ZIP_DEFLATED
    ) as z:
        for job in listing():
            d = root / job["id"]
            if not (d / "receipt.json").is_file():
                continue
            seal(d)
            for name, sha in json.loads((d / "receipt.json").read_text()).items():
                if digest(d / name) != sha:
                    raise ValueError("receipt mismatch")
            completed.append({k: job[k] for k in ("id", "spec", "results")})
            for f in d.rglob("*"):
                if (
                    f.is_file()
                    and (
                        f.suffix in (".json", ".parquet", ".npz")
                        or f.name == "progress.jsonl"
                    )
                    and f.name != "paper.json"
                ):
                    z.write(f, f.relative_to(root))
        if not completed:
            raise ValueError("no completed runs")
        z.writestr("comparison.json", json.dumps(completed, indent=2))
        if Path("runs/compute.json").exists():
            z.write("runs/compute.json", "compute.json")
    print(
        "INSIGHT_RESULTS.zip",
        len(completed),
        "completed jobs",
        digest(Path("INSIGHT_RESULTS.zip")),
    )


def run():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=[str(i) for i in range(10)] + ["zip", "list"])
    p.add_argument("variant", nargs="?")
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--config", default="insight.json")
    for k in ("seed", "fold", "seq", "years", "horizon", "batch", "base"):
        p.add_argument("--" + k, type=int)
    for k in ("data", "asset", "job"):
        p.add_argument("--" + k)
    a = p.parse_args()
    cfg = json.loads(Path(a.config).read_text())
    if a.stage == "list":
        for s, v in cfg["stages"].items():
            print(s, *v)
        return
    if a.stage == "zip":
        return collect()
    from ascension import main

    if a.stage == "9":
        if not a.job:
            p.error("pass --job runs/lab/...")
        result = main(["6", "--job", a.job])
        from portable import run as check

        check(Path(a.job), Path(a.data or "runs/sentinel/training"), False)
        return result
    choices = cfg["stages"][a.stage]
    key = a.variant or next(iter(choices))
    if key not in choices:
        p.error("choose " + " / ".join(choices))
    opt = {**cfg["options"], **choices[key]}
    opt.update(insight="0.6", experiment=a.stage + "-" + key)
    for k in ("seed", "fold", "seq", "horizon", "asset", "batch", "base"):
        if getattr(a, k) is not None:
            opt[k] = getattr(a, k)
    if a.stage == "2" and a.seq:
        opt["match"] = max(96, a.seq)
    size = opt.pop("size", "small")
    args = ["0"] if a.stage == "0" or a.cpu else ["4", "--size", size]
    if a.cpu:
        args += ["--cpu"]
    elif cfg.get("free_compute") is True and cfg["hourly_usd"] == 0:
        args += ["--free-compute"]
    if a.years is not None:
        args += ["--years", str(a.years)]
    if a.data:
        args += ["--data", a.data]
    if "half_life" in opt:
        args += ["--half_life", str(opt.pop("half_life"))]
    from market import digest
    from study import signature

    opt["implementation"] = signature(
        [
            digest(Path(x + ".py"))
            for x in (
                "ascension",
                "engine",
                "atlas",
                "neural",
                "research",
                "infer",
                "risk",
                "study",
                "score",
                "evaluation",
            )
        ]
    )
    import torch

    with reserve(Path("runs"), cfg, a.cpu) as (rate, spent, minutes):
        deadline = time.monotonic() + minutes * 60
        while True:
            try:
                return main(
                    args
                    + [
                        "--rate",
                        str(rate),
                        "--spent",
                        str(spent),
                        "--budget",
                        str(cfg["budget_usd"]),
                        "--minutes",
                        str((deadline - time.monotonic()) / 60),
                    ],
                    opt,
                )
            except torch.OutOfMemoryError:
                if a.cpu or a.stage == "0" or opt.get("batch", 128) <= 1:
                    raise
                opt["batch"] = opt.get("batch", 128) // 2
                print(
                    "OOM. Restarting under a new configuration with batch", opt["batch"]
                )
            torch.cuda.empty_cache()


if __name__ == "__main__":
    run()

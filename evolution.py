"""Progressive offline campaigns. No cloud provider operations."""

import os

os.environ["NVIDIA_TF32_OVERRIDE"] = "0"
import argparse, json, time, zipfile, csv, statistics, sys, shutil
from pathlib import Path
from chronos import ROOT, read, save, checked

QUEUE = ROOT / "queue.json"


def tasks(cfg, stages, variant=None):
    result = []
    for n in stages:
        stage = cfg["stages"][str(n)]
        if variant and variant not in stage:
            raise ValueError("choose from " + str(list(stage)))
        for key, options in stage.items():
            if variant and variant != key:
                continue
            if not key.replace("-", "").isalnum():
                raise ValueError("variant")
            c = dict(cfg["defaults"])
            c.update(options)
            c.update(
                name=f"{n}-{key}", threads=cfg["threads"], smoke=n == 0 or cfg["cpu"]
            )
            if n == 6:
                c["data"] = cfg.get("history_root", "runs/expanded/training")
            c["match"] = max(c["seq"], c["match"])
            if "control" in c:
                c["seq"], c["match"] = int(c["control"]), 96
            result.append(dict(stage=n, key=key, state="pending", config=c))
    return result


def estimate(queue, cfg):
    def seconds(task):
        c = task["config"]
        if task["stage"] == 10:
            return 1
        if c["smoke"]:
            return 25 if cfg["cpu"] else 10
        if "control" in c:
            return 20
        factor = {
            "micro": 0.8,
            "tiny": 1,
            "small": 1.7,
            "medium": 3,
            "large": 6,
            "experimental": 9,
        }[c["tier"]]
        return (
            (25 + 10 * c["seq"] / 64)
            * factor
            * (3 if task["stage"] == 6 else 1)
            * (1 + 0.2 * c["fold"])
            * max(1, c["epochs"] / 6)
        )

    secs = sum(seconds(t) for t in queue if t["state"] == "pending")
    return dict(
        estimated_seconds=round(secs, 2),
        active_usd=round(secs * (0 if cfg["cpu"] else cfg["hourly_usd"]) / 3600, 5),
        jobs=len(queue),
        basis="planning approximation only, excluding provider idle and setup",
    )


def holm(tests):
    # Include all completed primary stack runs with enough development days.
    adjusted = {}
    bound = 0.0
    for i, (job, p) in enumerate(sorted(tests.items(), key=lambda t: t[1])):
        bound = max(bound, min(1.0, p * (len(tests) - i)))
        adjusted[job] = bound
    return adjusted


def report():
    directory = ROOT / "summary"
    directory.mkdir(exist_ok=True, parents=True)
    rows = []
    group = {}
    importance = {}
    tests = {}
    for path in sorted((ROOT / "jobs").glob("*/receipt.json")):
        r = checked(path.parent.name)
        c = r["settings"]
        p = r["models"]["MIDAS"].get("paired_p")
        if p is not None and not c["smoke"]:
            tests[r["id"]] = p
        for k, v in r["models"].items():
            sim = v["simulation"]
            rows.append(
                dict(
                    job=r["id"],
                    model=k,
                    asset=c["asset"],
                    base=c["base"],
                    seq=c["seq"],
                    window=c["months"],
                    architecture=c["oracle"],
                    group="+".join(c["groups"]),
                    horizon=c["minutes_ahead"],
                    seed=c["seed"],
                    quarter=1 + c["fold"],
                    smoke=c["smoke"],
                    accuracy=v["accuracy"],
                    balanced=v["balanced_accuracy"],
                    mcc=v["mcc"],
                    macro_f1=v["macro_f1"],
                    directional_accuracy=v["directional_sign_accuracy"],
                    coverage=v["directional_coverage"],
                    log_loss=v["log_loss"],
                    ece=v["ece_10"],
                    **sim,
                )
            )
        identity = json.dumps(
            {k: v for k, v in c.items() if k not in ("name", "seed")}, sort_keys=True
        )
        group.setdefault(identity, {})[c["seed"]] = r["models"]["MIDAS"]["log_loss"]
        for k, v in r["permutation"].items():
            importance.setdefault(k, []).append(v)

    def stats(v):
        return dict(
            n=len(v),
            mean=statistics.mean(v),
            sd=statistics.pstdev(v),
            min=min(v),
            max=max(v),
        )

    save(
        directory / "summary.json",
        dict(
            rows=rows,
            holm_accuracy_vs_wait=holm(tests),
            seeds=[
                dict(settings=json.loads(k), loss=stats(list(v.values())))
                for k, v in group.items()
                if len(v) > 1
            ],
            importance={k: stats(v) for k, v in importance.items()},
            queue=read(QUEUE),
        ),
    )
    if rows:
        with (directory / "summary.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    lines = [
        "# Development evidence",
        "",
        "All returns are simulated. CPU smoke and small trade samples cannot establish a durable edge. Reviewed 2025 quarters are development data. Multiple comparisons are exploratory.",
        "",
        "| Job | Accuracy | Balanced | Net | Trades | Exit days | Without best | Double cost |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        if row["model"] == "MIDAS":
            lines.append(
                "| {job} | {accuracy:.2%} | {balanced:.2%} | {net_return:.2%} | {trades} | {days} | {without_best_trade:.2%} | {double_cost:.2%} |".format(
                    **row
                )
            )
    lines += [
        "",
        "## Paired accuracy vs WAIT",
        "One-sided weekly block bootstrap, Holm across available non-smoke MIDAS jobs. Exploratory only.",
    ] + [f"{k} adjusted p = {p:.5f}" for k, p in holm(tests).items()]
    if not tests:
        lines.append("Insufficient non-smoke evidence.")
    lines += ["", "## Campaign state"] + [
        str(t["config"]["name"]) + " — " + t["state"] + " " + t.get("error", "")
        for t in read(QUEUE, {}).get("jobs", [])
    ]
    (directory / "report.md").write_text("\n".join(lines), encoding="utf8")
    print(directory)


def export():
    report()
    dest = Path("EVOLUTION_RESULTS.zip")
    with zipfile.ZipFile(dest.with_suffix(".part"), "w", zipfile.ZIP_DEFLATED) as z:
        for receipt in (ROOT / "jobs").glob("*/receipt.json"):
            for k in [*read(receipt), "receipt.json"]:
                p = receipt.parent / k
                z.write(p, p.relative_to(ROOT))
        for p in [
            *list((ROOT / "summary").glob("*")),
            ROOT / "registry.json",
            ROOT / "coverage.json",
            QUEUE,
            Path("runs/compute.json"),
        ]:
            if p.is_file():
                z.write(p, p.relative_to(ROOT) if p.is_relative_to(ROOT) else p.name)
        for job in (ROOT / "jobs").glob("*/status.json"):
            if not (job.parent / "receipt.json").exists():
                z.write(job, job.relative_to(ROOT))
        for rec in Path("runs/lab").glob("*/receipt.json"):
            for p in rec.parent.glob("*"):
                if p.name in (
                    "spec.json",
                    "report.json",
                    "done.json",
                    "predictions.parquet",
                ):
                    z.write(p, "controls/" + rec.parent.name + "/" + p.name)
    with zipfile.ZipFile(dest.with_suffix(".part")) as z:
        if z.testzip():
            raise ValueError("CRC")
    dest.with_suffix(".part").replace(dest)
    print(dest, dest.stat().st_size)


def control(c, cpu, minutes, rate, spent, cfg):
    from ascension import main
    from evo.train import config_id

    args = ["0", "--cpu"] if cpu else ["4", "--size", "small"]
    if not cpu and not rate:
        args += ["--free-compute"]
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
            str(minutes),
            "--data",
            c["data"],
        ],
        dict(
            insight="0.6",
            experiment="2-" + c["control"],
            seq=int(c["control"]),
            match=96,
            asset=c["asset"],
            fold=c["fold"],
            seed=c["seed"],
            implementation=config_id({"control": "0.6"}),
        ),
    )


def queue_run(state, cfg):
    from insight import reserve
    from evo.train import train
    import torch

    end = time.monotonic() + cfg["minutes"] * 60
    for i, task in enumerate(state["jobs"]):
        if task["state"] == "done":
            if task.get("job"):
                if "control" in task["config"]:
                    from evo.train import verify

                    verify(Path("runs/lab") / task["job"])
                else:
                    checked(task["job"])
            continue
        if task["state"] == "eliminated":
            continue
        c = task["config"]
        if task["stage"] == 10:
            task["state"] = "done"
            save(QUEUE, state)
            report()
            continue
        if task["stage"] == 7 and c["tier"] != "micro":
            prior = [
                checked(t["job"])
                for t in state["jobs"][:i]
                if t["stage"] == 7 and t["state"] == "done"
            ]
            if (
                not prior
                or prior[-1]["validation_loss"]
                >= prior[-1]["validation_majority_logloss"]
            ):
                task.update(state="eliminated", error="No smaller validation winner")
                save(QUEUE, state)
                continue
        remaining = (end - time.monotonic()) / 60
        if remaining <= 0:
            print("Soft time limit. Queue saved.")
            break
        task.update(state="running")
        save(QUEUE, state)
        try:
            with reserve(Path("runs"), dict(cfg, minutes=remaining), cfg["cpu"]) as (
                rate,
                spent,
                minutes,
            ):
                deadline = time.monotonic() + minutes * 60
                if "control" in c:
                    job = control(c, cfg["cpu"], minutes, rate, spent, cfg)
                else:
                    while True:
                        try:
                            job = train(c, cfg["cpu"], deadline, rate, spent)
                            break
                        except torch.OutOfMemoryError:
                            if cfg["cpu"] or c["batch"] <= 1:
                                raise
                            c["batch"] //= 2
                            save(QUEUE, state)
                        torch.cuda.empty_cache()
            task.update(job=job.name, state="done")
            task.pop("error", None)
        except BaseException as e:
            task.update(state="pending", error=type(e).__name__ + " " + str(e)[:240])
            save(QUEUE, state)
            report()
            raise
        save(QUEUE, state)
    report()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "action",
        choices=[
            "check",
            "diagnose",
            "stage",
            "campaign",
            "resume",
            "status",
            "export",
            "report",
        ],
    )
    p.add_argument("choice", nargs="?")
    p.add_argument("variant", nargs="?")
    p.add_argument("--config", default="evolution.json")
    p.add_argument("--results", default="../TEST-RESULTS/MIDAS-v0.6")
    p.add_argument("--plan", action="store_true")
    a = p.parse_args()
    cfg = read(Path(a.config))
    if type(cfg["cpu"]) is not bool or not 1 <= cfg["threads"] <= 128:
        raise ValueError("cpu must be boolean, choose 1-128 threads")
    for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(cfg["threads"])
    if a.action == "diagnose":
        from evo.diagnose import run

        return run(a.results)
    if a.action == "check":
        from engine import hardware
        from evo.data import load

        print(hardware("cpu" if cfg["cpu"] else "cuda"))
        print(load(dict(cfg["defaults"], smoke=True))[-1]["blocks"])
        return
    if a.action == "status":
        for t in read(QUEUE, {}).get("jobs", []):
            print(t["config"]["name"], t["state"], t.get("job", ""), t.get("error", ""))
        print(
            "Active USD estimate",
            sum(x["usd"] for x in read(Path("runs/compute.json"), []))
            + cfg["prior_usd"],
        )
        return
    if a.action == "export":
        return export()
    if a.action == "report":
        return report()
    if a.action == "resume":
        state = read(QUEUE)
        if not state or cfg["cpu"] != state["cpu"]:
            raise ValueError("restore original queue and device")
    else:
        stages = (
            cfg["campaigns"][a.choice] if a.action == "campaign" else [int(a.choice)]
        )
        jobs = tasks(cfg, stages, a.variant)
        state = dict(cpu=cfg["cpu"], jobs=jobs)
    print(estimate(state["jobs"], cfg), flush=True)
    if a.plan:
        return
    if a.action != "resume" and QUEUE.exists():
        import hashlib

        previous = QUEUE.read_bytes()
        save(
            ROOT / "queues" / (hashlib.sha256(previous).hexdigest() + ".json"),
            json.loads(previous),
        )
    save(QUEUE, state)
    queue_run(state, cfg)


if __name__ == "__main__":
    main()

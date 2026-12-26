"""Registry, manual imports and paper observation log. No executable model formats."""

import argparse, json, hashlib, shutil, time
from pathlib import Path

ROOT = Path("runs/lab")


def read(p, default=None):
    return json.loads(p.read_text(encoding="utf8")) if p.exists() else default


def listing():
    entries = []
    for d in sorted(ROOT.glob("*"), key=lambda p: p.stat().st_mtime, reverse=True):
        if not (d / "spec.json").exists():
            continue
        spec = read(d / "spec.json")
        status = read(d / "status.json", {})
        history = (
            [
                json.loads(line)
                for line in (d / "progress.jsonl").read_text().splitlines()
                if line.endswith("}")
            ]
            if (d / "progress.jsonl").exists()
            else []
        )
        report = read(d / "report.json", {})
        entries.append(
            dict(
                id=d.name,
                spec=spec,
                status=status,
                history=history,
                results={
                    k: dict(
                        accuracy=v["metrics"]["accuracy"],
                        balanced=v["metrics"]["balanced_accuracy"],
                        accepted=v["metrics"].get("accepted_counts"),
                        loss=v["metrics"]["log_loss"],
                        trades=v["simulation"]["trades"],
                        net=v["simulation"]["net_return"],
                    )
                    for k, v in report.get("models", {}).items()
                },
            )
        )
    return entries


def verify(d):
    hashes = read(d / "hashes.json")
    for name in ("model.json", "weights.npz", "scout-lite.json", "example.json"):
        p = d / "bundle" / name
        if hashlib.sha256(p.read_bytes()).hexdigest() != hashes["bundle/" + name]:
            raise ValueError(name)
    if read(d / "spec.json")["schema"] != read(d / "bundle/model.json")["schema"]:
        raise ValueError("schema mismatch")


def transfer(src):
    for job in src.iterdir():
        if not (job / "report.json").exists():
            continue
        verify(job)
        target = ROOT / job.name
        if target.exists():
            verify(target)
            if read(target / "hashes.json") != read(job / "hashes.json"):
                raise ValueError("ID collision")
            if (job / "atlas.json").exists() and not (target / "atlas.json").exists():
                shutil.copyfile(job / "atlas.json", target / "atlas.json")
            continue
        (target / "bundle").mkdir(parents=True)
        for p in [
            "spec.json",
            "status.json",
            "report.json",
            "hashes.json",
            "progress.jsonl",
            "done.json",
            "bundle/example.json",
            "bundle/model.json",
            "bundle/weights.npz",
            "bundle/scout-lite.json",
        ]:
            shutil.copyfile(job / p, target / p)
        for name in ("atlas.json", "availability.json"):
            if (job / name).is_file():
                shutil.copyfile(job / name, target / name)
        verify(target)


def observe(job, features, window, times, schema):
    from infer import Bundle
    import numpy as np

    verify(job)
    b = Bundle(job / "bundle")
    p = b.named(features, window, times, schema)
    row = dict(
        decision=int(times[-1]),
        due=int(times[-1])
        + b.meta.get("base", 15) * 60 * (b.meta["delay"] + b.meta["horizon"]),
        scores={k: v.tolist() for k, v in p.items()},
        shift=float(
            np.mean(
                np.abs(
                    (np.asarray(window[-1]) - b.weights["mean"]) / b.weights["scale"]
                )
                > 3
            )
        ),
    )
    with (job / "paper.jsonl").open("a") as f:
        print(json.dumps(row), file=f)
    return row


def outcome(job, decision, asof, value):
    rows = [json.loads(line) for line in (job / "paper.jsonl").read_text().splitlines()]
    if not any(
        r["decision"] == decision and r["due"] <= asof <= time.time() for r in rows
    ):
        raise ValueError("not due")
    with (job / "outcomes.jsonl").open("a") as f:
        print(
            json.dumps(dict(decision=decision, observed=asof, realized_return=value)),
            file=f,
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["import", "compare", "select", "rollback"])
    parser.add_argument("name", nargs="?")
    args = parser.parse_args()
    if args.action == "import":
        transfer(Path(args.name))
    elif args.action == "compare":
        for job in listing():
            print(job["id"], job["results"])
    else:
        path = ROOT / "selection.json"
        state = read(path, {})
        name = args.name if args.action == "select" else state.get("previous")
        if not name or Path(name).name != name:
            raise ValueError("invalid selection")
        verify(ROOT / name)
        path.write_text(json.dumps(dict(current=name, previous=state.get("current"))))

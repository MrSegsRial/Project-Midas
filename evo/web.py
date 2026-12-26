"""Read-only, bounded local research views. Standard library only."""

from pathlib import Path
from chronos import read, ROOT


def payload(key=None):
    jobs = {}
    for d in sorted(
        (ROOT / "jobs").glob("*"), key=lambda p: p.stat().st_mtime, reverse=True
    ):
        if d.is_symlink() or not (d / "spec.json").exists():
            continue
        summary = read(d / "report.json", {})
        jobs[d.name] = dict(
            config=read(d / "spec.json"),
            status=read(d / "status.json", {}),
            created=summary.get("created"),
            metrics={
                k: {
                    a: v.get(a)
                    for a in (
                        "accuracy",
                        "balanced_accuracy",
                        "directional_sign_accuracy",
                        "macro_f1",
                        "log_loss",
                        "ece_10",
                        "precision",
                        "recall",
                        "simulation",
                        "regimes",
                        "cutoffs",
                        "buy",
                        "sell",
                    )
                }
                for k, v in summary.get("models", {}).items()
            },
        )
    if key:
        if key not in jobs:
            return {}
        d = ROOT / "jobs" / key
        p = d / "replay.json"
        return dict(
            replay=read(p) if p.is_file() and p.stat().st_size < 8000000 else None,
            report=read(d / "report.json", {}),
            dataset=read(d / "dataset.json", {}),
            history=[
                __import__("json").loads(row)
                for row in (d / "progress.jsonl").read_text().splitlines()[-80:]
                if row.endswith("}")
            ]
            if (d / "progress.jsonl").is_file()
            else [],
        )
    coverage = read(ROOT / "coverage.json", read(Path("evidence/coverage.json"), {}))
    return dict(
        jobs=jobs,
        registry=read(ROOT / "registry.json", {}),
        coverage={
            k: {field: value for field, value in d.items() if field != "parts"}
            for k, d in coverage.items()
        },
        storage=sum(p.stat().st_size for p in ROOT.rglob("*") if p.is_file()),
        queue=[
            (t["config"]["name"], t["state"])
            for t in read(ROOT / "queue.json", {}).get("jobs", [])
        ],
    )

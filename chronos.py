"""Manual historical lifecycle. No scheduler daemon or deployment API."""

import argparse, json, datetime as dt, hashlib, os
from pathlib import Path

ROOT = Path("runs/evolution")


def read(p, default=None):
    return json.loads(p.read_text()) if p.exists() else default


def save(p, v):
    p.parent.mkdir(exist_ok=True, parents=True)
    temp = p.with_suffix(".part")
    temp.write_text(json.dumps(v, indent=2, allow_nan=False))
    os.replace(temp, p)


def checked(name):
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError("job ID")
    job = ROOT / "jobs" / name
    h = read(job / "receipt.json")
    if not h or "report.json" not in h:
        raise ValueError("missing receipt")
    for k, v in h.items():
        p = (job / k).resolve()
        if (
            not p.is_relative_to(job.resolve())
            or hashlib.sha256(p.read_bytes()).hexdigest() != v
        ):
            raise ValueError(k)
    return read(job / "report.json")


def drift(frame):
    import numpy as np

    parts = np.array_split(np.arange(len(frame)), 2)
    if min(map(len, parts)) < 40:
        raise ValueError("insufficient replay")

    def summary(d):
        p = d[["MIDAS_0", "MIDAS_1", "MIDAS_2"]].to_numpy()
        conf = p.max(1)
        direction = p.argmax(1) - 1
        y = d.y.to_numpy(int)
        good = direction + 1 == y
        bins = np.minimum((10 * conf).astype(int), 9)
        ece = sum(abs((conf - good)[bins == i].sum()) for i in range(10)) / len(d)
        idx = direction != 0
        return dict(
            ood=d.ood.mean(),
            high=d.context_high.mean(),
            confidence=conf.mean(),
            ece=ece,
            abstain=(conf < 0.55).mean(),
            directional_accuracy=(
                np.sign(d.actual.to_numpy()[idx]) == direction[idx]
            ).mean()
            if idx.any()
            else None,
            **{f"class_{i}": (y == i).mean() for i in range(3)},
            **{f"prediction_{i}": (direction + 1 == i).mean() for i in range(3)},
        )

    a, b = [summary(frame.iloc[ix]) for ix in parts]
    return {
        k: dict(
            first=None if a[k] is None else float(a[k]),
            last=None if b[k] is None else float(b[k]),
            delta=float(b[k] - a[k]) if a[k] is not None and b[k] is not None else None,
        )
        for k in a
    }


def eligible(candidate, champion, cfg):
    import math

    if not all(
        math.isfinite(candidate[k])
        for k in ("validation_loss", "validation_ece", "validation_majority_logloss")
    ):
        return False
    if candidate["settings"]["smoke"]:
        return False
    loss = candidate["validation_loss"]
    if (
        loss > cfg["max_logloss"]
        or candidate["validation_ece"] > cfg["max_ece"]
        or loss >= candidate["validation_majority_logloss"]
    ):
        return False
    if champion:
        for key in (
            "asset",
            "data",
            "fold",
            "minutes_ahead",
            "label",
            "fixed_bp",
            "factor",
            "costs",
            "base",
            "match",
            "embargo",
        ):
            if candidate["settings"][key] != champion["settings"][key]:
                return False
        if champion["validation_loss"] - loss < cfg["min_gain"]:
            return False
    return True


def due(cfg, age, alert):
    mode = cfg["schedule"]
    if mode == "manual":
        return False
    if mode == "drift":
        return alert
    return age >= {"weekly": 7, "monthly": cfg["review_days"]}[mode]


def review(action, name, cfg, approve=False):
    path = ROOT / "registry.json"
    state = read(path, dict(champion=None, previous=None, history=[], reviews={}))
    if action == "status":
        return state
    if action == "rollback":
        if not state["previous"]:
            raise ValueError("no approved predecessor")
        checked(state["previous"])
        state["champion"], state["previous"] = state["previous"], None
    else:
        import pandas as pd

        r = checked(name)
        prev = checked(state["champion"]) if state["champion"] else None
        scores = drift(pd.read_parquet(ROOT / "jobs" / name / "predictions.parquet"))
        alert = any(abs(v["delta"] or 0) > cfg["drift_delta"] for v in scores.values())
        age = (
            dt.datetime.now(dt.timezone.utc) - dt.datetime.fromisoformat(r["created"])
        ).days
        ok = eligible(r, prev, cfg)
        if prev:

            def cohort(job):
                meta = read(ROOT / "jobs" / job / "dataset.json")
                if not meta:
                    raise ValueError("missing dataset")
                return meta["source"], meta["blocks"]["policy"]

            ok = ok and cohort(name) == cohort(state["champion"])
        state["reviews"][name] = dict(
            eligible=ok,
            validation_loss=r["validation_loss"],
            drift=scores,
            alert=alert,
            review_due=due(cfg, age, alert),
            age_days=age,
            version=r["version"],
        )
        if action == "promote":
            if not approve or not ok or state["champion"] == name:
                raise ValueError("manual approval and eligible new candidate required")
            state["previous"], state["champion"] = state["champion"], name
        if (
            action == "review"
            and cfg["auto_rollback"]
            and state["champion"] == name
            and alert
            and state["previous"]
        ):
            return review("rollback", None, cfg)
    state["history"].append(
        dict(
            action=action,
            job=name,
            utc=dt.datetime.now(dt.timezone.utc).isoformat(),
            champion=state["champion"],
        )
    )
    save(path, state)
    return state


def main():
    p = argparse.ArgumentParser()
    p.add_argument(
        "action",
        choices=["inventory", "update", "status", "review", "promote", "rollback"],
    )
    p.add_argument("name", nargs="?")
    p.add_argument("--approve", action="store_true")
    p.add_argument("--start", default="2024-01-01")
    p.add_argument("--config", default="evolution.json")
    a = p.parse_args()
    if a.action in ("inventory", "update"):
        if a.action == "update":
            from history import fetch

            fetch(a.name, a.start, "2026-01-01")
        from evo.inventory import inventory

        inventory()
        return
    print(
        json.dumps(
            review(a.action, a.name, read(Path(a.config))["chronos"], a.approve),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()

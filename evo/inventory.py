"""Verify development partitions without reading market rows beyond 2025."""

from pathlib import Path
import pandas as pd
import json
from market import checked, ASSETS, write_json
from study import signature


def inventory():
    out = {}
    for asset in ASSETS:
        parts = []
        for p in sorted(Path("data/raw", asset).glob("*.parquet")):
            if p.name[:10] >= "2026-01-01":
                continue
            info = json.loads(p.with_suffix(".json").read_text())
            if pd.Timestamp(info["end"]) > pd.Timestamp("2026-01-01", tz="UTC"):
                raise ValueError("holdout")
            checked(p)
            t = pd.read_parquet(p, columns=["open"]).index
            if (
                len(t) != info["rows"]
                or not t.is_unique
                or not t.is_monotonic_increasing
                or t[0] < pd.Timestamp(info["start"])
                or t[-1] >= pd.Timestamp(info["end"])
            ):
                raise ValueError(p)
            if parts and t[0] <= pd.Timestamp(parts[-1]["last"]):
                raise ValueError("overlap")
            parts.append(
                dict(
                    first=str(t[0]),
                    last=str(t[-1]),
                    rows=len(t),
                    absent=info["absent_minutes"],
                    sha=info["parquet_sha256"],
                    bytes=p.stat().st_size,
                )
            )
        if parts:
            n = sum(x["rows"] for x in parts)
            first, last = parts[0]["first"], parts[-1]["last"]
            out[asset] = dict(
                rows=n,
                first=first,
                last=last,
                minutes_without_bar=int(
                    (pd.Timestamp(last) - pd.Timestamp(first)).total_seconds() / 60
                )
                + 1
                - n,
                bytes=sum(x["bytes"] for x in parts),
                version=signature(parts),
                parts=parts,
            )
            print(asset, n, first, last)
    write_json(out, Path("runs/evolution/coverage.json"))
    return out


if __name__ == "__main__":
    inventory()

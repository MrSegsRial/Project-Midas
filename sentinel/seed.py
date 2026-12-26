"""Portable, data-only JSON seed for an empty installation. No executable SQL."""

import gzip
import json
from pathlib import Path

from .db import connect, signature

TABLES = (
    "events",
    "notices",
    "releases",
    "periods",
    "revisions",
    "observations",
    "providers",
    "partitions",
)
FILES = ("BTCUSDT.json", "XAUUSD.json")
DEFAULT = Path(__file__).with_name("seed.json.gz")


def export(root, path):
    db = connect(root)
    db.execute("BEGIN")
    if {r[0] for r in db.execute("SELECT name FROM providers")} - {
        "Fed",
        "ECB",
        "Speeches",
        "BLS",
        "FRED",
        "BEA",
    }:
        raise ValueError("do not redistribute private feeds")
    data = {
        k: [list(r) for r in db.execute(f"SELECT * FROM {k} ORDER BY 1,2")]
        for k in TABLES
    }
    data["digest"] = signature(db)
    db.close()
    data["reports"] = {f: json.loads((root / f).read_text()) for f in FILES}
    path.write_bytes(
        gzip.compress(
            json.dumps(data, ensure_ascii=False, separators=(",", ":")).encode(),
            mtime=0,
        )
    )


def restore(root, path=DEFAULT):
    db = connect(root)
    try:
        if (
            db.execute("SELECT count(*) FROM providers").fetchone()[0]
            or not path.exists()
        ):
            return
        data = json.loads(gzip.decompress(path.read_bytes()))
        with db:
            for table in TABLES:
                rows = data[table]
                if rows:
                    db.executemany(
                        f"INSERT INTO {table} VALUES("
                        + ",".join("?" * len(rows[0]))
                        + ")",
                        rows,
                    )
            if signature(db) != data["digest"]:
                raise ValueError("seed integrity failure")
            for f in FILES:
                if not (root / f).exists():
                    (root / f).write_text(
                        json.dumps(data["reports"][f], indent=2), encoding="utf8"
                    )
            db.execute("UPDATE providers SET state='offline'")
    finally:
        db.close()

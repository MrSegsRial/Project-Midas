"""Single writer, per-partition commits, optional external calendar and MT5 imports."""

import csv
import datetime as dt
import json
import logging
import os
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path
from urllib.error import HTTPError

from . import bls, providers
from .db import Writer, connect, epoch
from .fetch import Fetch

PARSER = "4.4"
LOG = logging.getLogger("sentinel")


def ingest(w, rows):
    for row in rows:
        scheduled = epoch(row["scheduled"])
        key = w.event(
            row["kind"],
            row["name"],
            row["scheduled"][:10],
            row["units"],
            row["importance"],
            key=str(row["id"]),
            country=row["country"],
            currency=row["currency"],
        )
        known = epoch(row["known"]) if row.get("known") else w.at
        w.notice(key, scheduled, known, row.get("previous"), row.get("forecast"))
        if row.get("published"):
            when = epoch(row["published"])
            w.release(
                key,
                epoch(row.get("available") or w.at),
                row.get("first"),
                anchor=when,
                published=when,
            )
        for rev in row.get("revisions", []):
            w.revision(key, rev["available"], rev["value"])


def external(ctx):
    url = os.environ["SENTINEL_URL"]
    if "?" in url or "@" in url:
        raise ValueError("use plain HTTPS endpoint")
    token = os.getenv("SENTINEL_TOKEN")
    fields = json.loads(os.environ.get("SENTINEL_FIELDS", "{}"))

    def read(w, raw):
        rows = json.loads(raw)
        if isinstance(rows, dict):
            rows = rows["events"]
        ingest(w, ({fields.get(k, k): v for k, v in r.items()} for r in rows))

    ctx.parse(
        url,
        read,
        headers={"Authorization": "Bearer " + token} if token else {},
        ttl=900,
    )


def bridge(ctx):
    path = Path(os.environ["SENTINEL_MT5"])
    with path.open(encoding="utf-8-sig", newline="") as f, ctx.db:
        ctx.latest = int(path.stat().st_mtime)
        ingest(
            Writer(ctx.db, ctx.name, "local MT5 calendar", ctx.latest),
            csv.DictReader(f),
        )


SOURCES = {
    "FRED": providers.fred,
    "ECB": providers.ecb,
    "Fed": providers.federal,
    "Speeches": providers.speeches,
    "BEA": providers.bea,
    "BLS": bls.collect,
}
OPTIONAL = {
    "ALFRED": ("FRED_API_KEY", providers.alfred),
    "External": ("SENTINEL_URL", external),
    "MT5": ("SENTINEL_MT5", bridge),
}


class Context:
    def __init__(self, db, fetch, name, start, detail_start):
        self.db, self.fetch, self.name = db, fetch, name
        self.start, self.detail_start = start, detail_start
        self.today = str(dt.datetime.now(dt.UTC).date())
        self.latest = 0
        self.failures = []
        self.throttled = False

    def parse(
        self,
        url,
        parse,
        ttl=86400,
        skip=True,
        secret_url=None,
        headers=None,
        immutable=False,
    ):
        if self.throttled:
            return
        try:
            old = self.db.execute(
                "SELECT retrieved,parser FROM partitions WHERE provider=? AND url=?",
                (self.name, url),
            ).fetchone()
            if (
                skip
                and old
                and old[1] == PARSER
                and (immutable or time.time() - old[0] < ttl)
            ):
                self.latest = max(self.latest, old[0])
                return
            raw, at = self.fetch.get(secret_url or url, ttl, key=url, headers=headers)
            with self.db:
                parse(Writer(self.db, self.name, url, at), raw)
                self.db.execute(
                    "INSERT OR REPLACE INTO partitions VALUES(?,?,?,?)",
                    (self.name, url, at, PARSER),
                )
            self.latest = max(self.latest, at)
        except Exception as exc:  # noqa: BLE001 - isolate failed provider and redact sensitive URLs
            reason = type(exc).__name__
            if isinstance(exc, HTTPError):
                reason += str(exc.code)
                self.throttled = exc.code in (401, 403, 429)
            if self.name == "BLS":
                reason += (
                    " "
                    + url.split("/")[-1]
                    + " · retaining cache. Check separate FRED snapshots"
                )
            self.failures.append(reason)
            LOG.warning(
                "%s %s %s",
                self.name,
                reason,
                url if not secret_url and not headers else "private request",
            )


def collect(
    root,
    only=None,
    start="2003-01-01",
    detail_start="2024-01-01",
    offline=False,
    interval=1.1,
    days=60,
    mb=160,
):
    root = Path(root)
    db = connect(root)
    if not LOG.handlers:
        LOG.setLevel(logging.INFO)
        log = RotatingFileHandler(
            root / "collector.log", maxBytes=262144, backupCount=3, encoding="utf8"
        )
        log.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
        LOG.addHandler(log)
    fetch = Fetch(root, offline, interval)
    providers = dict(SOURCES)
    providers.update({n: f for n, (key, f) in OPTIONAL.items() if os.getenv(key)})
    if only and "BLS_API" in only.split(","):
        providers["BLS_API"] = bls.public_api
    if only:
        providers = {k: providers[k] for k in only.split(",")}
    queue = list(providers.items())
    for name, run in queue:
        ctx = Context(db, fetch, name, start, detail_start)
        changes = db.total_changes
        downloads = fetch.downloads
        try:
            run(ctx)
        except Exception as exc:  # noqa: BLE001 - isolate failed provider and redact sensitive URLs
            ctx.failures.append(type(exc).__name__)
        prior = db.execute(
            "select success from providers where name=?", (name,)
        ).fetchone()
        if ctx.failures and not ctx.latest and prior and prior[0]:
            ctx.latest = prior[0]
        state = (
            "offline"
            if offline
            else ("partial" if ctx.latest else "error")
            if ctx.failures
            else ("updated" if fetch.downloads > downloads else "cached")
        )
        note = f"{len(ctx.failures)} failed" + (
            " • " + ctx.failures[0] if ctx.failures else ""
        )
        print(
            name, state, note, db.total_changes - changes, "database writes", flush=True
        )
        if (
            name == "BLS"
            and ctx.failures
            and not offline
            and "BLS_API" not in providers
        ):
            queue.append(("BLS_API", bls.public_api))
        LOG.info("%s %s %s", name, state, note)
        with db:
            db.execute(
                """INSERT INTO providers VALUES(?,?,?,?,?) ON CONFLICT(name) DO UPDATE SET
              checked=excluded.checked,success=coalesce(excluded.success,success),state=excluded.state,note=excluded.note""",
                (name, int(time.time()), ctx.latest or None, state, note),
            )
    db.close()
    if not offline:
        fetch.prune(days, mb)

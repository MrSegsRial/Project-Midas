"""Append-only knowledge timeline. All stored instants are UTC Unix seconds."""

import datetime as dt
import json
import math
import sqlite3
from hashlib import sha256
from pathlib import Path
from zoneinfo import ZoneInfo

UTC = dt.UTC
NY = ZoneInfo("America/New_York")


def epoch(value):
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        value = dt.datetime.fromisoformat(value)
    if value.tzinfo is None:
        raise ValueError("timestamp must include offset")
    return math.ceil(value.timestamp())


def local(day, hm, zone=NY):
    naive = dt.datetime.fromisoformat(day + "T" + hm)
    aware = naive.replace(tzinfo=zone)
    if aware.utcoffset() != aware.replace(fold=1).utcoffset():
        raise ValueError("ambiguous or nonexistent local time")
    return epoch(aware)


def iso(t):
    return dt.datetime.fromtimestamp(t, UTC).isoformat() if t is not None else None


def connect(root):
    root = Path(root)
    root.mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(root / "sentinel.sqlite", timeout=30)
    db.row_factory = sqlite3.Row
    db.executescript("""
    PRAGMA journal_mode=WAL;
    PRAGMA foreign_keys=ON;
    CREATE TABLE IF NOT EXISTS events(
      id TEXT PRIMARY KEY, kind TEXT NOT NULL, name TEXT NOT NULL, country TEXT, currency TEXT,
      importance TEXT CHECK(importance IN ('high','medium','low')), units TEXT, day TEXT NOT NULL,
      source TEXT, url TEXT, retrieved INTEGER);
    CREATE INDEX IF NOT EXISTS dates ON events(day);
    CREATE TABLE IF NOT EXISTS notices(
      event TEXT REFERENCES events, known INTEGER, scheduled INTEGER, previous REAL, forecast REAL,
      url TEXT, retrieved INTEGER, PRIMARY KEY(event,known));
    CREATE TABLE IF NOT EXISTS releases(
      event TEXT PRIMARY KEY REFERENCES events, published INTEGER, available INTEGER NOT NULL,
      anchor INTEGER, actual REAL, timing TEXT, url TEXT, retrieved INTEGER);
    CREATE TABLE IF NOT EXISTS revisions(
      event TEXT REFERENCES events, available INTEGER, value REAL, url TEXT, retrieved INTEGER,
      PRIMARY KEY(event,available));
    CREATE TABLE IF NOT EXISTS periods(event TEXT PRIMARY KEY REFERENCES events, period TEXT);
    CREATE TABLE IF NOT EXISTS observations(
      series TEXT, day TEXT, available INTEGER, value REAL, units TEXT, source TEXT,
      vintage TEXT, url TEXT, retrieved INTEGER, PRIMARY KEY(series,day,source,available));
    CREATE TABLE IF NOT EXISTS providers(
      name TEXT PRIMARY KEY, checked INTEGER, success INTEGER, state TEXT, note TEXT);
    CREATE TABLE IF NOT EXISTS partitions(
      provider TEXT, url TEXT, retrieved INTEGER, parser TEXT, PRIMARY KEY(provider,url));
    CREATE INDEX IF NOT EXISTS obs_time ON observations(available);
    CREATE INDEX IF NOT EXISTS release_time ON releases(available);
    """)
    return db


def num(x):
    if x in (None, "", "."):
        return None
    n = float(x)
    if not math.isfinite(n):
        raise ValueError("non-finite observation")
    return n


class Writer:
    def __init__(self, db, source, url, at):
        self.db, self.source, self.url, self.at = db, source, url, at

    def event(
        self,
        kind,
        name,
        day,
        units="",
        importance="high",
        *,
        key=None,
        eu=False,
        url=None,
        country=None,
        currency=None,
    ):
        dt.date.fromisoformat(day)
        key = f"{self.source}/{key or kind + '/' + day}"
        self.db.execute(
            "INSERT OR IGNORE INTO events VALUES(?,?,?,?,?,?,?,?,?,?,?)",
            (
                key,
                kind,
                name,
                country or ("EA" if eu else "US"),
                currency or ("EUR" if eu else "USD"),
                importance,
                units,
                day,
                self.source,
                url or self.url,
                self.at,
            ),
        )
        if self.db.execute(
            "SELECT kind,units FROM events WHERE id=?", (key,)
        ).fetchone()[:] != (kind, units):
            raise ValueError("event identity changed")
        return key

    def notice(self, key, scheduled, known=None, previous=None, forecast=None):
        known = self.at if known is None else epoch(known)
        scheduled = epoch(scheduled)
        if known > self.at:
            raise ValueError("future knowledge")
        args = (scheduled, num(previous), num(forecast))
        last = self.db.execute(
            "SELECT scheduled,previous,forecast FROM notices WHERE event=? AND known<=? ORDER BY known DESC LIMIT 1",
            (key, known),
        ).fetchone()
        if last and last[:] == args:
            return
        self.db.execute(
            "INSERT OR IGNORE INTO notices VALUES(?,?,?,?,?,?,?)",
            (key, known, *args, self.url, self.at),
        )

    def release(
        self,
        key,
        available,
        actual=None,
        *,
        anchor=None,
        published=None,
        timing="published",
    ):
        available = epoch(available)
        if available > self.at or any(t and t > available for t in (published, anchor)):
            raise ValueError("invalid release availability")
        self.db.execute(
            "INSERT OR IGNORE INTO releases VALUES(?,?,?,?,?,?,?,?)",
            (key, published, available, anchor, num(actual), timing, self.url, self.at),
        )

    def revision(self, key, available, value):
        available = epoch(available)
        first = self.db.execute(
            "SELECT available FROM releases WHERE event=?", (key,)
        ).fetchone()
        if not first or available <= first[0] or available > self.at:
            raise ValueError("invalid vintage")
        self.db.execute(
            "INSERT OR IGNORE INTO revisions VALUES(?,?,?,?,?)",
            (key, available, num(value), self.url, self.at),
        )

    def observation(self, series, day, value, units, available=None):
        available = self.at if available is None else available
        if available > self.at:
            return
        value = num(value)
        if value is None:
            return
        kind = "snapshot" if self.source in ("FRED", "BLS_API") else "vintage"
        if kind == "snapshot":
            prev = self.db.execute(
                "SELECT value FROM observations WHERE series=? AND day=? AND source=? ORDER BY available DESC LIMIT 1",
                (series, day, self.source),
            ).fetchone()
            if prev and prev[0] == value:
                return
        self.db.execute(
            "INSERT OR IGNORE INTO observations VALUES(?,?,?,?,?,?,?,?,?)",
            (
                series,
                day,
                available,
                value,
                units,
                self.source,
                kind,
                self.url,
                self.at,
            ),
        )


def signature(db):
    digest = sha256()
    for table in ("events", "releases", "notices", "revisions", "observations"):
        for row in db.execute(f"SELECT * FROM {table} ORDER BY 1,2,3,4"):
            digest.update(
                json.dumps(tuple(row), separators=(",", ":")).encode() + b"\n"
            )
    return digest.hexdigest()

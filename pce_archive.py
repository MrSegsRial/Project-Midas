"""Optional, separate vintage of verified BEA news releases for SENTINEL."""

import argparse, calendar, datetime as dt, hashlib, json, re, time, urllib.request
from pathlib import Path
from sentinel.providers import clean, BEA
from sentinel.bls import change
from sentinel.db import local, connect, Writer
from sentinel.seed import restore


def parse(raw, period):
    text = clean(raw).replace("‑", "-")
    stamp = re.search(
        r"EMBARGOED UNTIL RELEASE AT (\d+:\d+) a\.m\. (EST|EDT), \w+, (\w+ \d+, \d{4})",
        text,
        re.I,
    )
    if not stamp or "Personal Income and Outlays, " + period not in text:
        raise ValueError("unverified title or embargo")
    d = dt.datetime.strptime(stamp[3], "%B %d, %Y").date()
    t = local(str(d), stamp[1].zfill(5))
    from sentinel.db import NY

    if d.year >= 2026 or dt.datetime.fromtimestamp(t, NY).tzname() != stamp[2]:
        raise ValueError("time zone or date")
    m = re.search("From the preceding month, (.{1,600})", text, re.I)
    if not m:
        raise ValueError("month basis")
    s = m[1].split("From the same month")[0]
    headline = change(s, r"^the PCE price index(?: for \w+)?")
    core = change(s, r"Excluding food and energy, the PCE price index")
    if headline is None or core is None:
        raise ValueError("missing original values")
    return dict(day=str(d), anchor=t, PCE=headline, CORE_PCE=core, period=period)


def collect():
    path = Path("runs/bea-archive")
    path.mkdir(exist_ok=True, parents=True)
    rows = []
    for year in (2023, 2024):
        for month in range(1, 13):
            date = (
                dt.date(year - 1, 12, 1) if month == 1 else dt.date(year, month - 1, 1)
            )
            period = calendar.month_name[date.month] + " " + str(date.year)
            url = (
                BEA
                + f"/news/{year}/personal-income-and-outlays-"
                + period.lower().replace(" ", "-")
            )
            p = path / (period + ".html")
            try:
                if not p.exists():
                    time.sleep(1.2)
                    with urllib.request.urlopen(url, timeout=10) as r:
                        if not r.url.startswith(BEA + "/news/"):
                            raise ValueError("source")
                        p.write_bytes(r.read(1500000))
                rec = parse(p.read_text(encoding="utf8"), period)
                rows.append(
                    dict(
                        rec,
                        url=url,
                        retrieved=int(p.stat().st_mtime),
                        sha256=hashlib.sha256(p.read_bytes()).hexdigest(),
                    )
                )
                print(rec, flush=True)
            except (ValueError, OSError) as ex:
                print(period, ex, flush=True)
    if rows:
        Path("runs/bea-archive.json").write_text(json.dumps(rows, indent=2))


def prepare():
    from sentinel.dataset import prepare as build

    root = Path("runs/with-pce")
    restore(root)
    db = connect(root)
    with db:
        for row in json.loads(Path("sentinel/pce-original.json").read_text()):
            w = Writer(db, "BEA", row["url"], row["retrieved"])
            for kind, name in [("PCE", "PCE price index"), ("CORE_PCE", "Core PCE")]:
                key = w.event(kind, name, row["day"], "% m/m")
                w.release(
                    key,
                    row["anchor"] + 60,
                    row[kind],
                    anchor=row["anchor"],
                    timing="embargo + 1 min",
                )
    for asset in ["BTCUSDT", "XAUUSD"]:
        build(db, root, asset)
    db.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["collect", "prepare"])
    if p.parse_args().action == "collect":
        collect()
    else:
        prepare()

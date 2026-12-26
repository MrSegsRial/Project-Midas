"""Read-only localhost dashboard. No arbitrary file serving or remote assets."""

import json
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from .db import connect, iso, epoch
from .providers import SERIES

LABELS = {
    "CPIAUCSL": "CPI",
    "CPILFESL": "Core CPI",
    "PPIFIS": "PPI final demand",
    "PPIACO": "PPI commodities",
    "PAYEMS": "Nonfarm payrolls",
    "UNRATE": "Unemployment",
    "A191RL1Q225SBEA": "Real GDP growth",
    "PCEPI": "PCE",
    "PCEPILFE": "Core PCE",
    "ICSA": "Initial claims",
    "RSAFS": "Retail sales",
    "DFEDTAR": "Fed target",
    "DFEDTARU": "Fed upper",
    "DGS2": "2Y Treasury",
    "DGS10": "10Y Treasury",
}


def status(db, now):
    result = []
    for r in db.execute("SELECT * FROM providers ORDER BY name"):
        item = dict(r)
        item["stale"] = not r["success"] or now - r["success"] > 86400
        result.append(item)
    return result


def payload(db, root, params):
    now = int(time.time())
    cut = min(now, int(params.get("at") or now))
    replay = cut < now - 1
    day = iso(cut)[:10]
    q = "%" + params.get("q", "")[:80] + "%"
    impact = params.get("level", "") + "%"
    offset = max(0, int(params.get("page", 0))) * 12
    # Replay hides archive rows without any knowledge record. A modern schedule
    # snapshot must not appear as a historical forecast.
    base = """SELECT e.id,e.name,e.kind,e.day,e.source,e.importance,e.units,e.currency,
      n.scheduled,n.previous,n.forecast,r.actual,r.anchor,r.timing,r.available,
      (SELECT value FROM revisions WHERE event=e.id AND available<=:cut ORDER BY available DESC LIMIT 1) revision
      FROM events e LEFT JOIN releases r ON r.event=e.id AND r.available<=:cut
      LEFT JOIN notices n ON n.event=e.id AND n.known=(SELECT max(known) FROM notices
      WHERE event=e.id AND known<=:cut AND (r.available IS NULL OR known<coalesce(r.anchor,r.available)))
    """
    values = {"cut": cut, "day": day, "q": q, "level": impact, "offset": offset}

    def rows(sql):
        return [dict(x) for x in db.execute(base + sql, values)]

    future = rows(
        """WHERE n.scheduled>:cut AND r.available IS NULL ORDER BY n.scheduled,e.kind LIMIT 16"""
    )
    dates = (
        []
        if replay
        else rows(
            "WHERE e.day>:day AND n.scheduled IS NULL AND r.available IS NULL ORDER BY day LIMIT 6"
        )
    )
    past = rows("""WHERE (e.name||' '||kind||' '||source||' '||day) LIKE :q AND importance LIKE :level
        AND (r.available IS NOT NULL OR n.scheduled<=:cut OR (e.retrieved<=:cut AND day<=:day AND n.scheduled IS NULL))
        ORDER BY day DESC,kind LIMIT 13 OFFSET :offset""")
    trends = []
    for series in SERIES:
        if series == "DFEDTAR" and day > "2008-12-15":
            continue
        age_limit = (
            180
            if series == "A191RL1Q225SBEA"
            else 14
            if series in ("ICSA", "DGS2", "DGS10", "DFEDTARU")
            else 85
        )
        data = db.execute(
            """SELECT day,value,units,available FROM observations WHERE series=? AND available<=?
          AND source='FRED' ORDER BY day DESC,available DESC LIMIT 4""",
            (series, cut),
        ).fetchall()
        if not data:
            if not replay:
                trends.append(
                    dict(
                        label=LABELS[series],
                        series=series,
                        value=None,
                        units="",
                        day="unavailable",
                        change=None,
                    )
                )
            continue
        latest = data[0]
        other = next((r for r in data if r["day"] != latest["day"]), None)
        trends.append(
            dict(
                latest,
                label=LABELS[series]
                + (
                    " · stale"
                    if (cut - epoch(latest["day"] + "T00:00:00Z")) > 86400 * age_limit
                    else " · cached"
                    if now - latest["available"] > 86400
                    else " · current"
                ),
                series=series,
                change=latest["value"] - other["value"] if other else None,
            )
        )
    for code, label in {
        "CUSR0000SA0": "CPI",
        "CUSR0000SA0L1E": "Core CPI",
        "CES0000000001": "Payrolls",
        "LNS14000000": "Unemployment",
        "WPSFD4": "PPI",
    }.items():
        row = db.execute(
            "SELECT day,value,units,available FROM observations WHERE source='BLS_API' AND series=? AND available<=? ORDER BY day DESC,available DESC LIMIT 1",
            (code, cut),
        ).fetchone()
        if row:
            trends.append(
                dict(
                    row,
                    label=label
                    + " · BLS API snapshot"
                    + (
                        " · stale"
                        if cut - epoch(row["day"] + "T00:00:00Z") > 85 * 86400
                        else ""
                    ),
                    series=code,
                    change=None,
                )
            )
    groups = {}
    for asset in ("BTCUSDT", "XAUUSD", "EURUSD", "ETHUSDT"):
        path = root / (asset + ".json")
        if path.exists() and not replay:
            groups[asset] = json.loads(path.read_text())["groups"]
    return {
        "monitoring": params.get("_active") == "yes",
        "now": cut,
        "replay": replay,
        "upcoming": future,
        "dates": dates,
        "past": past,
        "trends": trends,
        "sources": status(db, now),
        "groups": groups,
        "storage": sum(p.stat().st_size for p in root.rglob("*") if p.is_file()),
    }


def serve(root, port=8765, show=False, active=False):
    root = Path(root)
    connect(root).close()
    comparison = Path("results/walk/comparison.html")

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            url = urlsplit(self.path)
            if self.headers.get("Host") not in (
                f"127.0.0.1:{port}",
                f"localhost:{port}",
            ):
                return self.send_error(403)
            mime = "text/html"
            if url.path == "/evolution":
                body = Path(__file__).with_name("evolution.html").read_bytes()
            elif url.path == "/evolution.json":
                from evo.web import payload as evolution_payload

                mime = "application/json"
                body = json.dumps(
                    evolution_payload(parse_qs(url.query).get("job", [None])[0]),
                    allow_nan=False,
                ).encode()
            elif url.path == "/atlas":
                body = Path(__file__).with_name("atlas.html").read_bytes()
            elif url.path == "/atlas.json":
                mime = "application/json"
                jobs = {
                    p.parent.name: p
                    for p in Path("runs/lab").glob("*/atlas.json")
                    if p.stat().st_size < 8 * 1024**2
                }
                key = parse_qs(url.query).get("job", [""])[0]
                body = (
                    jobs[key].read_bytes()
                    if key in jobs
                    else json.dumps(sorted(jobs)).encode()
                )
            elif url.path == "/lab.json":
                from lab import listing

                mime = "application/json"
                body = json.dumps(listing()).encode()
            elif url.path == "/lab":
                body = Path(__file__).with_name("lab.html").read_bytes()
            elif url.path == "/":
                body = Path(__file__).with_name("dashboard.html").read_bytes()
                if not comparison.exists():
                    body = body.replace(b'href="/comparison"', b"hidden")
            elif url.path == "/comparison" and comparison.exists():
                body = comparison.read_bytes().replace(b"http://127.0.0.1:8765/", b"/")
            elif url.path == "/api":
                mime = "application/json"
                db = connect(root)
                try:
                    db.execute("BEGIN")
                    values = {k: v[-1] for k, v in parse_qs(url.query).items()}
                    values["_active"] = "yes" if active else "no"
                    body = json.dumps(
                        payload(db, root, values), allow_nan=False
                    ).encode()
                except (ValueError, OverflowError):
                    return self.send_error(400)
                finally:
                    db.close()
            else:
                return self.send_error(404)
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Frame-Options", "DENY")
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1", port), Handler) as server:
        address = f"http://127.0.0.1:{port}/"
        print(address, flush=True)
        if show:
            webbrowser.open(address)
        server.serve_forever()

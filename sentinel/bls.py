"""BLS dated archive indexes, embargo notices and calendar."""

import datetime as dt
import re

from .db import local

BASE = "https://www.bls.gov"
SERIES = {
    "cpi": [
        ("CPI", "Consumer Price Index", "% m/m"),
        ("CORE_CPI", "Core CPI", "% m/m"),
    ],
    "ppi": [("PPI", "Producer Price Index", "% m/m")],
    "empsit": [
        ("NFP", "Nonfarm payrolls", "jobs"),
        ("UNRATE", "Unemployment rate", "%"),
    ],
}
LABELS = {
    "Consumer Price Index": "cpi",
    "Employment Situation": "empsit",
    "Producer Price Index": "ppi",
}


def calendar(w, raw):
    count = 0
    for block in raw.split("BEGIN:VEVENT")[1:]:
        m = re.search(r"DTSTART;TZID=(?:US-Eastern|America/New_York):(\d+T\d+)", block)
        title = re.search(r"SUMMARY:([^\r\n]+)", block)
        if not m or not title:
            continue
        time = dt.datetime.strptime(m[1], "%Y%m%dT%H%M%S")
        day = str(time.date())
        moment = local(day, str(time.time()))
        if moment < w.at:
            continue  # historical ICS snapshots do not certify publication
        label = title[1].strip()
        key = LABELS.get(label)
        if key:
            specs = SERIES[key]
        else:
            specs = [("BLS_" + re.sub("[^A-Z0-9]+", "_", label.upper()), label, "")]
        for spec in specs:
            event = w.event(*spec[:2], day, spec[2], "high" if key else "low")
            w.notice(event, moment)
        count += 1
    if "BEGIN:VEVENT" not in raw:
        raise ValueError("BLS calendar invalid")
    return count


def archive(raw, slug, start):
    found = {}
    for path, date in re.findall(
        r"(/news.release/(?:archives|history)/" + slug + r"_(\d{8})\.(?:htm|txt|pdf))",
        raw,
    ):
        day = str(dt.datetime.strptime(date, "%m%d%Y").date())
        if day >= start and (day not in found or found[day].endswith(".pdf")):
            found[day] = BASE + path
    if not found:
        raise ValueError("BLS index invalid")
    return found


def change(text, start):
    first = re.search(start, text, re.IGNORECASE)
    if not first:
        return None
    text = text[first.end() :]
    m = re.match(
        r" (?:also )?(?:was |were )?(unchanged|rose|fell|advanced|increased|declined|decreased|moved up|moved down|edged up|edged down|climbed|dropped)\b(?: (?:by )?(\d+\.\d+) percent)?",
        text,
        re.IGNORECASE,
    )
    if not m or re.search(
        r"year ago|over the year|(?:over|for|during|in) (?:the )?(?:2|two|12|twelve) months",
        text[m.end() : m.end() + 65].split(".")[0],
        re.IGNORECASE,
    ):
        return None
    if m[1].lower() == "unchanged":
        return 0.0
    if m[2] is not None:
        return float(m[2]) * (
            -1
            if re.search("fell|declined|decreased|down|dropped", m[1], re.IGNORECASE)
            else 1
        )


def numbers(slug, text):
    if slug == "cpi":
        return [
            change(text, r"\(CPI-U\)"),
            change(text, r"index for all items less food and energy"),
        ]
    if slug == "ppi":
        return [change(text, r"Producer Price Index for final demand")]
    n = re.search(
        r"total nonfarm payroll employment (increased|rose|edged up|grew|declined|fell|decreased|edged down)(?: by)? ([\d,]+,000)\b",
        text,
        re.IGNORECASE,
    )
    alt = re.search(
        r"total nonfarm payroll employment [^().]{1,65}\(([+-][\d,]+,000)\)",
        text,
        re.IGNORECASE,
    )
    jobs = (
        int(n[2].replace(",", ""))
        * (-1 if re.search("declined|fell|decreased|down", n[1], re.IGNORECASE) else 1)
        if n
        else int(alt[1].replace(",", ""))
        if alt
        else None
    )
    u = re.search(
        r"unemployment rate (?!for |among |of |in )(?:[^.,;]{1,50}?(?:at|to|was) )?(\d+\.\d+) percent",
        text[:2200],
        re.IGNORECASE,
    )
    return [jobs, float(u[1]) if u else None]


def bulletin(w, raw, slug, day):
    text = " ".join(raw.split())
    header = re.search(
        r"embargoed .{0,70}?until.{0,60}?8:30 a\.m\. \((?:ET|EST|EDT)\).{0,100}?\b([A-Za-z]+ \d{1,2}, \d{4})",
        text,
        re.IGNORECASE,
    )
    if not header or str(dt.datetime.strptime(header[1], "%B %d, %Y").date()) != day:
        return False
    anchor = local(day, "08:30")
    body = text[header.end() : header.end() + 160000]
    following = re.search(
        r"scheduled (?:to be released )?(?:for |on )?\w+, (\w+ \d{1,2}, \d{4}),? at 8:30 a\.m\. \((?:ET|EST|EDT)\)",
        body,
        re.IGNORECASE,
    )
    values = numbers(slug, body[:3900])
    if slug == "cpi" and (
        day < "2011-01-01"
        or re.search(
            r"\(CPI-U\)[^.]{0,60}\d\.\d percent [^.]{0,50}before seasonal",
            body,
            re.IGNORECASE,
        )
    ):
        values = [None, None]
    for spec, value in zip(SERIES[slug], values):
        k = w.event(*spec[:2], day, spec[2])
        w.notice(k, anchor)
        w.release(k, anchor + 60, value, anchor=anchor, timing="embargo + 1 min")
        if following:
            nd = str(dt.datetime.strptime(following[1], "%B %d, %Y").date())
            nxt = local(nd, "08:30")
            if 0 < nxt - anchor < 65 * 86400:
                w.notice(
                    w.event(*spec[:2], nd, spec[2]), nxt, anchor + 60, previous=value
                )
    if slug == "empsit":
        payroll_revisions(w, body, day, anchor)
    return True


def collect(ctx):
    ctx.parse(BASE + "/schedule/news_release/bls.ics", calendar, ttl=1800)
    details = []
    for slug, specs in SERIES.items():
        url = BASE + "/bls/news-release/" + slug + ".htm"

        def index(w, raw, slug=slug, specs=specs):
            for day, path in archive(raw, slug, ctx.start).items():
                for spec in specs:
                    w.event(*spec[:2], day, spec[2], url=path)
                if day >= ctx.detail_start and not path.endswith(".pdf"):
                    details.append((day, path, slug))

        ctx.parse(url, index, ttl=7200, skip=False)
    for day, url, slug in sorted(details):
        ctx.parse(
            url,
            lambda w, r, slug=slug, day=day: bulletin(w, r, slug, day),
            ttl=365 * 86400,
            immutable=True,
        )


def payroll_revisions(w, body, day, anchor):
    """Require the same reported period and the complete prior value chain."""
    title = re.search(r"THE EMPLOYMENT SITUATION [-–—]+ ([A-Z]+) (\d{4})", body)
    if not title:
        return
    period = dt.datetime.strptime(title[1] + title[2], "%B%Y")
    w.db.execute(
        "INSERT OR IGNORE INTO periods VALUES(?,?)",
        ("BLS/NFP/" + day, period.strftime("%Y-%m")),
    )
    for m in re.finditer(
        r"change (?:in total nonfarm payroll employment )?for (\w+) was revised (up|down) by ([\d,]+), from ([+-]?[\d,]+) to ([+-]?[\d,]+)\b",
        body,
        re.IGNORECASE,
    ):
        month = dt.datetime.strptime(m[1], "%B").month
        key = f"{period.year - int(month > period.month)}-{month:02d}"
        latest = w.db.execute(
            """SELECT r.event,coalesce((SELECT value FROM revisions v
            WHERE v.event=r.event AND v.available<? ORDER BY v.available DESC LIMIT 1),r.actual)
            FROM releases r JOIN periods p ON p.event=r.event WHERE p.period=? AND r.available<?""",
            (anchor, key, anchor),
        ).fetchall()
        delta, before, after = [int(m[i].replace(",", "")) for i in (3, 4, 5)]
        if (
            len(latest) == 1
            and latest[0][1] == before
            and after - before == delta * (1 if m[2] == "up" else -1)
        ):
            w.revision(latest[0][0], anchor + 60, after)


def public_api(ctx):
    """Official keyless Public Data API. Snapshots only, never release substitutes."""
    for code, units in [
        ("CUSR0000SA0", "index"),
        ("CUSR0000SA0L1E", "index"),
        ("CES0000000001", "thousand jobs"),
        ("LNS14000000", "%"),
        ("WPSFD4", "index"),
    ]:

        def parse(w, raw, code=code, units=units):
            import json

            result = json.loads(raw)
            if result["status"] != "REQUEST_SUCCEEDED":
                raise ValueError("BLS API status")
            data = result["Results"]["series"][0]
            if data["seriesID"] != code or not data["data"]:
                raise ValueError("missing series")
            for item in data["data"]:
                if (
                    re.fullmatch(r"M(0[1-9]|1[0-2])", item["period"])
                    and item["value"] != "-"
                ):
                    w.observation(
                        code,
                        item["year"] + "-" + item["period"][1:] + "-01",
                        item["value"],
                        units,
                    )

        ctx.parse(
            "https://api.bls.gov/publicAPI/v1/timeseries/data/" + code, parse, ttl=86400
        )

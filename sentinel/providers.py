"""Public official sources. Index dates are not publication instants."""

import csv
import datetime as dt
import io
import json
import os
import re
from fractions import Fraction
from html import unescape
from urllib.parse import urlencode

from . import bls
from .db import local

SERIES = {
    "CPIAUCSL": "index",
    "CPILFESL": "index",
    "PPIFIS": "index",
    "PPIACO": "index",
    "PAYEMS": "thousand jobs",
    "UNRATE": "%",
    "A191RL1Q225SBEA": "% annualized",
    "PCEPI": "index",
    "PCEPILFE": "index",
    "ICSA": "claims",
    "RSAFS": "USD million",
    "DFEDTAR": "%",
    "DFEDTARU": "%",
    "DGS2": "%",
    "DGS10": "%",
}
FED = "https://www.federalreserve.gov"
ECB = "https://www.ecb.europa.eu"
BEA = "https://www.bea.gov"


def clean(text):
    return " ".join(unescape(re.sub("<[^>]+>", "", text)).split())


def fred(ctx):
    for series, units in SERIES.items():

        def read(w, raw, series=series, units=units):
            records = csv.DictReader(io.StringIO(raw))
            if records.fieldnames != ["observation_date", series]:
                raise ValueError("unexpected CSV")
            for row in records:
                day = row["observation_date"]
                if ctx.start <= day < ctx.today:
                    w.observation(series, day, row[series], units)

        ctx.parse(
            "https://fred.stlouisfed.org/graph/fredgraph.csv?id=" + series,
            read,
            ttl=21600,
        )


def alfred(ctx):
    # All real-time intervals, including revisions. Never use intraday on vintage day.
    key = os.environ["FRED_API_KEY"]
    for series, units in SERIES.items():
        offset = 0
        while True:
            total = 0
            params = {
                "series_id": series,
                "realtime_start": ctx.start,
                "realtime_end": ctx.today,
                "observation_start": ctx.start,
                "output_type": 1,
                "offset": offset,
                "limit": 20000,
                "file_type": "json",
            }
            url = "https://api.stlouisfed.org/fred/series/observations?" + urlencode(
                params
            )

            def read(w, raw, series=series, units=units):
                nonlocal total
                batch = json.loads(raw)
                total = int(batch["count"])
                for item in batch["observations"]:
                    nextday = dt.date.fromisoformat(
                        item["realtime_start"]
                    ) + dt.timedelta(days=1)
                    w.observation(
                        series,
                        item["date"],
                        item["value"],
                        units,
                        local(str(nextday), "00:00"),
                    )

            ctx.parse(
                url, read, ttl=21600, skip=False, secret_url=url + "&api_key=" + key
            )
            offset += 20000
            if offset >= total:
                break


def speeches(ctx):
    def read(w, raw):
        for item in json.loads(raw):
            if "updateDate" in item:
                continue
            day = str(dt.datetime.strptime(item["d"].split()[0], "%m/%d/%Y").date())
            if day < ctx.start:
                continue
            title = clean(item["t"] + " • " + item["s"])
            if not re.search(
                "policy|econom|inflation|outlook|labor market", title, re.IGNORECASE
            ):
                continue
            w.event(
                "SPEECH",
                title,
                day,
                importance="medium",
                key=item["l"].strip("/"),
                url=FED + item["l"],
            )

    ctx.parse(FED + "/json/ne-speeches.json", read, ttl=3600)


def statement(w, raw, day):
    text = clean(raw).replace("‑", "-")
    match = re.search(
        r"For release at (\d+):(\d+) (a|p)\.m\. (?:EST|EDT|ET)\b", text, re.IGNORECASE
    )
    if not match or "FOMC statement" not in text:
        return
    h = int(match[1]) % 12 + (12 if match[3].lower() == "p" else 0)
    t = local(day, f"{h:02d}:{match[2]}")
    rate = re.search(
        r"target range for the federal funds rate (?:at|to|by [^,]{1,40}?,? to) [\d./-]+ to ([\d./-]+) percent",
        text,
        re.IGNORECASE,
    )
    actual = float(sum(Fraction(x) for x in rate[1].split("-"))) if rate else None
    eid = w.event("FOMC", "FOMC meeting • rate decision & statement", day, "% upper")
    w.notice(eid, t)
    w.release(eid, t + 60, actual, anchor=t, timing="release notice + 1 min")


def federal(ctx):
    links = {}

    def read(w, raw):
        for path, label in re.findall(
            r'href="(/[^"]+\.htm)">(Statement|HTML)</a>', raw
        ):
            d = re.search(r"monetary/?(?:\d{4}/)?(\d{8})(?:a|/default)?\.htm$", path)
            if d and (label == "Statement" or "pressreleases" in path):
                day = str(dt.datetime.strptime(d[1], "%Y%m%d").date())
                if day >= ctx.start:
                    links[day] = FED + path
                    w.event(
                        "FOMC",
                        "FOMC meeting • rate decision & statement",
                        day,
                        "% upper",
                        url=FED + path,
                    )
        for m in re.finditer(
            r"(?:Minutes(?:</a>)?|fomcminutes\d+\.htm\">HTML</a>)\s*(?:<br>\s*)?\(Released (\w+) (\d+), (\d{4})\)",
            raw,
            re.IGNORECASE,
        ):
            day = str(
                dt.datetime.strptime(f"{m[1][:3]} {m[2]} {m[3]}", "%b %d %Y").date()
            )
            if day >= ctx.start:
                w.event("MINUTES", "FOMC minutes", day, importance="medium")
        for year, panel in re.findall(
            r"(\d{4}) FOMC Meetings</a>(.*?)(?=class=\"panel-heading\"|\Z)",
            raw,
            re.DOTALL,
        ):
            for month, date in re.findall(
                r"fomc-meeting__month[^>]*><strong>(\w+)</strong>.*?fomc-meeting__date[^>]*>([\d-]+)",
                panel,
                re.DOTALL,
            ):
                day = str(
                    dt.datetime.strptime(
                        f"{month[:3]} {date.split('-')[-1]} {year}", "%b %d %Y"
                    ).date()
                )
                if day >= ctx.today:
                    w.event(
                        "FOMC",
                        "FOMC meeting • rate decision & statement",
                        day,
                        "% upper",
                    )

    ctx.parse(FED + "/monetarypolicy/fomccalendars.htm", read, ttl=7200, skip=False)
    for y in range(int(ctx.start[:4]), int(ctx.today[:4]) - 5):
        ctx.parse(
            FED + f"/monetarypolicy/fomchistorical{y}.htm",
            read,
            ttl=365 * 86400,
            skip=False,
        )
    for day, url in sorted(links.items(), reverse=True):
        if day >= ctx.detail_start:
            ctx.parse(url, lambda w, r, day=day: statement(w, r, day), immutable=True)


def ecb(ctx):
    def read(w, raw):
        matches = re.findall(
            r'<dt isoDate="([\d-]+)">[^<]*<div[^>]*>[^<]+</div></dt>\s*<dd><div class="title"><a href="([^"]+)"[^>]*>\s*Monetary policy decisions',
            raw,
            re.IGNORECASE,
        )
        if not matches:
            raise ValueError("ECB archive format")
        for day, path in matches:
            if day >= ctx.start:
                w.event(
                    "ECB", "ECB monetary policy decisions", day, eu=True, url=ECB + path
                )

    for y in range(int(ctx.start[:4]), int(ctx.today[:4]) + 1):
        ctx.parse(
            ECB + f"/press/govcdec/mopo/{y}/html/index_include.en.html",
            read,
            ttl=21600 if y == int(ctx.today[:4]) else 31536000,
        )


def bea_detail(w, raw, day, specs, t):
    text = clean(raw).replace("‑", "-")
    m = re.search(
        r"EMBARGOED UNTIL RELEASE AT (\d+:\d+) a\.m\. (?:EST|EDT|ET), \w+, (\w+ \d+, \d+)",
        text,
        re.IGNORECASE,
    )
    if (
        not m
        or str(dt.datetime.strptime(m[2], "%B %d, %Y").date()) != day
        or local(day, m[1].zfill(5)) != t
    ):
        return
    if specs[0][0] == "GDP":
        values = [
            bls.change(
                text.replace(" at an annual rate of ", " "),
                r"real gross domestic product \(GDP\)",
            )
        ]
    else:
        p = re.search(r"From the preceding month, (.{1,270})", text, re.IGNORECASE)
        body = p[1] if p else ""
        values = [
            bls.change(body, r"^the PCE price index(?: for \w+)?"),
            bls.change(body, r"Excluding food and energy, the PCE price index"),
        ]
    for (kind, name, units), value in zip(specs, values):
        w.release(
            w.event(kind, name, day, units),
            t + 60,
            value,
            anchor=t,
            timing="embargo + 1 min",
        )


def bea(ctx):
    links = {}

    def read(w, raw):
        year = re.search(r">Year (\d{4})</th>", raw)[1]
        for tr in raw.split("</tr>"):
            m = re.search(
                r'class="release-date">(\w+ \d+)</div>\s*<small[^>]*>(\d+:\d+ [AP]M)</small>.*?class="release-title[^>]*>([^<]+)',
                tr,
                re.DOTALL,
            )
            if not m:
                continue
            title = clean(m[3])
            if title.startswith("Personal Income and Outlays"):
                specs = [
                    ("PCE", "PCE price index", "% m/m"),
                    ("CORE_PCE", "Core PCE", "% m/m"),
                ]
            elif (
                title.startswith(("Gross Domestic Product", "GDP (Advance"))
                and "Advance" in title
            ):
                specs = [("GDP", "Real GDP • advance estimate", "% annualized")]
            else:
                continue
            date = dt.datetime.strptime(
                m[1] + " " + year + " " + m[2], "%B %d %Y %I:%M %p"
            )
            day = str(date.date())
            if day < ctx.start:
                continue
            t = local(day, str(date.time()))
            path = re.search(r'href="(/news/\d{4}/[^"]+)"', tr)
            url = BEA + path[1] if path else w.url
            for kind, name, units in specs:
                w.notice(w.event(kind, name, day, units, url=url), t)
            if path and t < w.at and day >= ctx.detail_start:
                links[url] = (day, specs, t)

    for slug in ("full-" + str(int(ctx.today[:4]) - 1), "full", "next-year"):
        ctx.parse(BEA + "/news/schedule/" + slug, read, ttl=14400, skip=False)
    for url, args in links.items():
        ctx.parse(url, lambda w, r, args=args: bea_detail(w, r, *args), immutable=True)

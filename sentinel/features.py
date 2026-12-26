"""Event-driven as-of sweep. Independent of pandas, torch and calendar networking."""

import math
from collections import defaultdict, deque
from statistics import mean, stdev

from .db import epoch

DAY = 86400
FAMILY = {"CORE_CPI": "CPI", "CORE_PCE": "PCE", "UNRATE": "NFP"}
NAN = float("nan")


def timeline(db, reactions=()):
    entries = []
    for r in db.execute("""SELECT known,event,scheduled,importance,kind,forecast FROM notices
          JOIN events ON id=event"""):
        entries.append((r[0], 0, tuple(r[1:])))
    for r in db.execute(
        """SELECT available,event,kind,actual,anchor FROM releases JOIN events ON id=event"""
    ):
        entries.append((r[0], 1, tuple(r[1:])))
    for r in db.execute(
        """SELECT available,series,day,value FROM observations WHERE series IN ('DGS2','DGS10')"""
    ):
        entries.append((r[0], 2, tuple(r[1:])))
    for r in reactions:
        if r["minutes"] == 15:
            entries.append(
                (max(r["known"], r["time"] + 900), 3, (r["kind"], r["post"]))
            )
    return sorted(entries, key=lambda e: e[:2])


def sweep(db, timestamps, reactions=()):
    """Sorted decisions only. Each entry becomes visible at its own knowledge time."""
    updates = iter(timeline(db, reactions))
    pending = next(updates, None)
    schedule = {}
    forecasts = {}
    announced = set()
    values = defaultdict(lambda: deque(maxlen=4))
    surprises = defaultdict(lambda: deque(maxlen=36))
    vol = defaultdict(lambda: deque(maxlen=32))
    recent = deque()
    yields = defaultdict(dict)
    last_change = {}
    last_s = last_t = None
    prev = -1
    for now in timestamps:
        if now <= prev:
            raise ValueError("decisions must increase")
        prev = now
        while pending and pending[0] <= now:
            when, op, args = pending
            if op == 0:
                key, t, impact, kind, fcast = args
                if key not in announced:
                    schedule[key] = (t, impact, FAMILY.get(kind, kind))
                    if when < t and fcast is not None:
                        forecasts[key] = (fcast, when)
            elif op == 1:
                key, kind, x, anchor = args
                announced.add(key)
                schedule.pop(key, None)
                last_t = when
                slot = (when, FAMILY.get(kind, kind))
                if not recent or recent[-1] != slot:
                    recent.append(slot)
                if x is not None:
                    values[kind].append((when, x))
                f, known = forecasts.get(key, (None, 0))
                if x is not None and f is not None and known < (anchor or when):
                    raw = x - f
                    past = surprises[kind]
                    sd = stdev(past) if len(past) >= 3 else 0
                    z = (raw - mean(past)) / sd if sd else NAN
                    last_s = (when, raw, z)
                    past.append(raw)
            elif op == 2:
                series, day, x = args
                yields[series][day] = x
                days = sorted(yields[series])[-2:]
                if len(days) == 2:
                    last_change[series] = (
                        epoch(days[-1] + "T00:00:00Z"),
                        100 * (yields[series][days[1]] - yields[series][days[0]]),
                    )
                yields[series] = {day: yields[series][day] for day in days}
            else:
                kind, x = args
                vol[kind].append(x)
            pending = next(updates, None)
        while recent and now - recent[0][0] > 7 * DAY:
            recent.popleft()
        schedule = {k: r for k, r in schedule.items() if r[0] > now}
        upcoming = set(schedule.values())
        t, _, kind = min(upcoming, default=(NAN, None, None))
        delta, z = last_s[1:] if last_s and now - last_s[0] <= 7 * DAY else (NAN, NAN)
        age = (now - last_t) / 60 if last_t else NAN
        row = {
            "until_min": (t - now) / 60,
            "since_min": age,
            "high_24h": sum(
                at <= now + DAY and imp == "high" for at, imp, _ in upcoming
            ),
            "density_7d": len(recent),
            "surprise": delta,
            "abs_surprise": abs(delta),
            "surprise_z": z,
            "prior_event_rms15": mean(vol[kind]) if vol.get(kind) else NAN,
            "stale_45d": int(last_t is None or age > 45 * 1440),
        }
        for name in ("CPI", "CORE_CPI", "PCE", "FOMC"):
            hist = values[name]
            age = (now - hist[-1][0]) / DAY if hist else NAN
            valid = age <= (100 if name == "FOMC" else 65)
            diff = hist[-1][1] - hist[-2][1] if valid and len(hist) >= 2 else NAN
            row[name + "_age_days"] = age
            row[name + "_last"] = hist[-1][1] if valid else NAN
            row[name + "_change"] = diff
            if name == "FOMC":
                row["policy_direction"] = (
                    float(diff > 0) - float(diff < 0) if math.isfinite(diff) else NAN
                )
        for name in ("DGS2", "DGS10"):
            stamp, x = last_change.get(name, (0, NAN))
            row[name + "_bp"] = x if now - stamp <= 7 * DAY else NAN
        yield {"s_" + k: v for k, v in row.items()}

"""Validated UTC minute partitions. No gap filling or credentialed services."""

import hashlib
import io
import json
import os
import shutil
import subprocess
import tempfile
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

COLS = ["open", "high", "low", "close", "volume"]
ROOT = Path("data")
CRYPTO = ("BTCUSDT", "ETHUSDT")
ASSETS = (*CRYPTO, "EURUSD", "XAUUSD")
EARLIEST = {
    "BTCUSDT": "2017-08-17",
    "ETHUSDT": "2017-08-17",
    "EURUSD": "2003-05-04",
    "XAUUSD": "2003-05-05",
}
DAY = pd.Timedelta(days=1)


def utc(value):
    t = pd.Timestamp(value)
    return t.tz_localize("UTC") if t.tz is None else t.tz_convert("UTC")


def dates(start, end):
    a, z = utc(start), utc(end)
    if (
        a != a.normalize()
        or z != z.normalize()
        or not a < z <= pd.Timestamp.now(tz="UTC").normalize()
    ):
        raise ValueError("Use completed UTC dates with start before exclusive end")
    return a, z


def months(start, end):
    return pd.date_range(utc(start).replace(day=1), utc(end) - DAY, freq="MS")


def verify_index(df):
    if not isinstance(df.index, pd.DatetimeIndex):
        raise TypeError("Expected time index")
    return clean(df.reset_index(drop=True).assign(timestamp=df.index.astype(str)))


def clean(df):
    df = df.copy()
    t = df.pop("timestamp")
    # Numeric timestamps may be milliseconds (Dukascopy/older Binance) or microseconds.
    num = pd.to_numeric(t, errors="coerce")
    if num.notna().all():
        if num.mod(1).ne(0).any():
            raise ValueError("Fractional epoch")
        result = pd.Series(pd.NaT, index=t.index, dtype="datetime64[ns, UTC]")
        mask = num.abs() >= 1e14
        result.loc[mask] = pd.to_datetime(num[mask], unit="us", utc=True)
        result.loc[~mask] = pd.to_datetime(num[~mask], unit="ms", utc=True)
        t = result
    elif num.notna().any():
        raise ValueError("Mixed ISO and epoch timestamps")
    else:
        t = pd.to_datetime(t, utc=True, errors="raise", format="mixed")
    for c in COLS:
        if c not in df:
            df[c] = np.nan
        df[c] = pd.to_numeric(df[c], errors="raise")
    df.index = pd.DatetimeIndex(t, name="time")
    df = df[COLS].sort_index()
    if df.index.hasnans or not (df.index == df.index.floor("min")).all():
        raise ValueError("Bad minute timestamps")
    if df.index.has_duplicates:
        dup = df[df.index.duplicated(keep=False)]
        if (dup.groupby(level=0).nunique(dropna=False) > 1).any().any():
            raise ValueError("Conflicting duplicate candles")
        df = df[~df.index.duplicated()]
    p = df[COLS[:4]]
    if (
        not np.isfinite(p).all().all()
        or (p <= 0).any().any()
        or (df.high < p[["open", "close", "low"]].max(axis=1)).any()
        or (df.low > p[["open", "close", "high"]].min(axis=1)).any()
    ):
        raise ValueError("Invalid OHLC")
    if not np.isfinite(df.volume.dropna()).all() or (df.volume < 0).any():
        raise ValueError("Negative or infinite volume")
    return df


def atomic(path, save):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, suffix=".part")
    os.close(fd)
    try:
        save(Path(tmp))
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def write_parquet(df, path):
    atomic(path, lambda p: df.to_parquet(p, compression="zstd"))


def write_json(obj, path):
    atomic(
        path,
        lambda p: p.write_text(
            json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8"
        ),
    )


def digest(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1024**2), b""):
            h.update(block)
    return h.hexdigest()


def get(url):
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=45) as r:
                data = r.read(16 * 1024**2 + 1)
                if r.status != 200 or len(data) > 16 * 1024**2:
                    raise ValueError("Unexpected archive response")
                return data
        except urllib.error.HTTPError as e:
            if e.code < 500 or attempt == 3:
                raise
        except (TimeoutError, urllib.error.URLError):
            if attempt == 3:
                raise
        time.sleep(2**attempt)


def binance(asset, day, daily=False, interval="1m"):
    stamp = day.strftime("%Y-%m-%d" if daily else "%Y-%m")
    name = f"{asset}-{interval}-{stamp}"
    period = "daily" if daily else "monthly"
    url = f"https://data.binance.vision/data/spot/{period}/klines/{asset}/{interval}/{name}.zip"
    expected = get(url + ".CHECKSUM").decode().split()[0]
    body = get(url)
    if hashlib.sha256(body).hexdigest() != expected:
        raise ValueError("Archive SHA256 mismatch")
    with zipfile.ZipFile(io.BytesIO(body)) as z:
        if z.namelist() != [name + ".csv"] or z.infolist()[0].file_size > 32 * 1024**2:
            raise ValueError("Unexpected archive contents")
        with z.open(name + ".csv") as f:
            raw = pd.read_csv(f, header=None, dtype=str, skip_blank_lines=False)
    if (
        raw.shape[1] != 12
        or raw.isna().any().any()
        or not raw[0].str.fullmatch("[0-9]+").all()
    ):
        raise ValueError("Malformed Binance record")
    # Some early Binance archives contain rolling off-grid minutes. Never round them.
    stamp = raw[0].astype("int64")
    rejected = stamp.mod(np.where(stamp >= 10**14, 60000000, 60000)) != 0
    omitted = stamp[rejected].tolist()
    if omitted:
        print("Excluded off-grid Binance records", len(omitted))
    raw = raw.loc[~rejected]
    df = clean(raw.iloc[:, :6].set_axis(["timestamp", *COLS], axis=1))
    if df.volume.isna().any():
        raise ValueError("Missing exchange volume")
    limit = day + (DAY if daily else pd.offsets.MonthBegin())
    if df.empty or df.index.min() < day or df.index.max() >= limit:
        raise ValueError("Wrong archive interval")
    return df, {"url": url, "sha256": expected, "excluded_timestamps": omitted}


def import_csv(paths):
    return clean(
        pd.concat(
            [pd.read_csv(p, skip_blank_lines=False) for p in paths], ignore_index=True
        )
    )


def dukascopy(asset, lo, hi, interval="m1"):
    exe = shutil.which("npx.cmd" if os.name == "nt" else "npx")
    if not exe:
        raise RuntimeError("Install Node.js 22 LTS with npm, or import a UTC CSV")
    with tempfile.TemporaryDirectory() as temp:
        cmd = [
            exe,
            "--yes",
            "dukascopy-node@1.52.0",
            "-i",
            asset.lower(),
            "-from",
            str(lo.date()),
            "-to",
            str(hi.date()),
            "-t",
            interval,
            "-p",
            "bid",
            "-v",
            "-f",
            "csv",
            "--directory",
            temp,
            "--batch-size",
            "4",
            "--batch-pause",
            "1000",
            "--waf-mode",
            "off",
            "--rate-limit-retries",
            "0",
            "--no-waf-token-cache",
        ]
        subprocess.run(
            cmd, check=True, timeout=600, env={**os.environ, "NODE_USE_ENV_PROXY": "1"}
        )
        files = list(Path(temp).rglob("*.csv"))
        if len(files) != 1:
            raise ValueError(
                "Dukascopy returned no unique CSV. Check access or use import"
            )
        df = import_csv(files)
        return df, {
            "provider": "Dukascopy BID",
            "client": "dukascopy-node@1.52.0",
            "csv_sha256": digest(files[0]),
        }


def gaps(df, lo, hi):
    # Count every absent minute, including scheduled closures. Never assert a holiday.
    minutes = int((hi - lo) / pd.Timedelta(minutes=1))
    ticks = np.r_[-1, ((df.index - lo) // pd.Timedelta(minutes=1)).to_numpy(), minutes]
    missing = np.diff(ticks) - 1
    return {
        "rows": len(df),
        "absent_minutes": minutes - len(df),
        "gap_count": int((missing > 0).sum()),
        "longest_gap_min": int(missing.max()),
    }


def save_part(df, path, lo, hi, source):
    if df.empty:
        raise ValueError("No observed candles. Check dates, closures and source access")
    write_parquet(df, path)
    meta = dict(
        start=str(lo),
        end=str(hi),
        source=source,
        **gaps(df, lo, hi),
        bytes=path.stat().st_size,
        parquet_sha256=digest(path),
    )
    write_json(meta, path.with_suffix(".json"))
    return meta


def checked(path):
    info = json.loads(path.with_suffix(".json").read_text())
    if info["parquet_sha256"] != digest(path):
        raise ValueError(f"Damaged partition {path}")
    return info


def download(asset, start, end):
    if asset not in ASSETS:
        raise ValueError("Unsupported asset")
    start, end = dates(EARLIEST[asset] if start == "earliest" else start, end)
    target = ROOT / "raw" / asset
    target.mkdir(parents=True, exist_ok=True)
    chunks = []
    today = pd.Timestamp.now(tz="UTC").normalize()
    for m in months(start, end):
        lo, hi = max(m, start), min(m + pd.offsets.MonthBegin(), end)
        if asset in CRYPTO and m + pd.offsets.MonthBegin() > today:
            chunks.extend(
                (d, d + DAY, True) for d in pd.date_range(lo, hi, inclusive="left")
            )
        else:
            chunks.append((lo, hi, False))
    print(
        f"{len(chunks)} partitions. Rough disk estimate {(end - start).days * 1440 * 40 / 1e6:.1f} MB at 40 bytes/minute, excluding scratch space."
    )
    for i, (lo, hi, daily) in enumerate(chunks, 1):
        path = target / f"{lo:%Y-%m-%d}_{hi:%Y-%m-%d}.parquet"
        log = {"time": str(pd.Timestamp.now(tz="UTC")), "part": path.name}
        try:
            try:
                meta = checked(path)
                if (meta["start"], meta["end"]) != (str(lo), str(hi)):
                    raise ValueError("Wrong date metadata")
                log["status"] = "cached"
            except (OSError, ValueError, KeyError):
                if asset in CRYPTO:
                    df, source = binance(
                        asset, lo if daily else lo.replace(day=1), daily
                    )
                else:
                    df, source = dukascopy(asset, lo, hi)
                df = df[(df.index >= lo) & (df.index < hi)]
                meta = save_part(df, path, lo, hi, source)
                log["status"] = "saved"
            log.update(meta)
            print(
                f"[{i}/{len(chunks)}] {log['status']} {path} {meta['rows']} rows, {meta['absent_minutes']} absent minutes incl. closures",
                flush=True,
            )
        except Exception as exc:
            log.update(status="error", error=str(exc))
            raise
        finally:
            with (target / "progress.jsonl").open("a", encoding="utf-8") as f:
                print(json.dumps(log), file=f)


def import_files(asset, paths):
    if not paths:
        raise ValueError("No CSVs matched")
    for path in paths:
        sha = digest(path)
        for i, chunk in enumerate(
            pd.read_csv(path, chunksize=50000, skip_blank_lines=False)
        ):
            df = clean(chunk)
            if df.empty:
                raise ValueError("Empty input")
            for month, part in df.groupby(pd.Grouper(freq="MS")):
                if part.empty:
                    continue
                p = (
                    ROOT
                    / "raw"
                    / asset
                    / f"{month:%Y-%m}-import-{sha[:16]}-{i}.parquet"
                )
                save_part(
                    part,
                    p,
                    month,
                    month + pd.offsets.MonthBegin(),
                    {"csv_sha256": sha, "file": Path(path).name},
                )
                print("Imported", p, len(part))


def partitions(asset, start=None, end=None):
    # Only v0.2 manifests are trusted. Group overlaps by month before resampling.
    paths = sorted((ROOT / "raw" / asset).glob("*.parquet"))
    if not paths:
        raise ValueError("No data. Run download or import first")
    groups = {}
    for p in paths:
        if not p.with_suffix(".json").exists():
            raise ValueError(
                f"Unverified {p}. Use a fresh data folder and download or import again"
            )
        meta = json.loads(p.with_suffix(".json").read_text())
        lo, hi = utc(meta["start"]), utc(meta["end"])
        if (start and hi <= utc(start)) or (end and lo >= utc(end)):
            continue
        groups.setdefault(lo.replace(day=1), []).append(p)
    for month, items in sorted(groups.items()):
        acc = None
        for p in items:
            checked(p)
            d = pd.read_parquet(p)
            if (
                d.empty
                or d.index.min() < month
                or d.index.max() >= month + pd.offsets.MonthBegin()
            ):
                raise ValueError(f"Wrong month in {p}")
            acc = verify_index(d if acc is None else pd.concat([acc, d]))
        if start:
            acc = acc[acc.index >= utc(start)]
        if end:
            acc = acc[acc.index < utc(end)]
        if not acc.empty:
            yield month, acc

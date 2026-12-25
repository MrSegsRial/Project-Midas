"""Resumable downloads for frozen MIDAS 0.3 UTC archive dates."""

import subprocess
import sys
import time
import zipfile

import pandas as pd

from market import download, months


def collect(symbol, start="2024-01-01", end="2026-01-01"):
    failed = []
    for m in months(start, end):
        try:
            download(symbol, str(m.date()), str((m + pd.offsets.MonthBegin()).date()))
        except (
            ValueError,
            OSError,
            RuntimeError,
            subprocess.SubprocessError,
            zipfile.BadZipFile,
        ) as exc:
            print("Missing partition", symbol, m, exc, flush=True)
            failed.append(str(m.date()))
            if len(failed) >= 3:
                break
            time.sleep(5)
    if failed:
        raise RuntimeError(f"Re-run after checking provider availability: {failed}")


if __name__ == "__main__":
    collect(*sys.argv[1:])

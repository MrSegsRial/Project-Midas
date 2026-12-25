"""Small interactive front end to the same validated downloader used by the CLI."""

import subprocess
import zipfile

from market import ASSETS, EARLIEST, dates, download


def main():
    print("MIDAS | Historical one-minute data only")
    for n, asset in enumerate(ASSETS, 1):
        print(f"{n}. {asset}  first archive date {EARLIEST[asset]}")
    choice = input("Choose a number [1]: ").strip() or "1"
    if choice not in [str(i + 1) for i in range(len(ASSETS))]:
        raise ValueError("Select one of the listed instruments")
    symbol = ASSETS[int(choice) - 1]
    if symbol in ("XAUUSD", "EURUSD"):
        print(
            "Uses Node.js and npm to run dukascopy-node 1.52.0. Try one weekday first."
        )
    first = input("Start date in UTC [2024-01-03]: ").strip() or "2024-01-03"
    limit = input("End date in UTC, excluded [2024-01-04]: ").strip() or "2024-01-04"
    dates(first, limit)
    download(symbol, first, limit)
    print(f"Done. See data/raw/{symbol} for candles and progress.jsonl.")


if __name__ == "__main__":
    try:
        main()
    except (
        ValueError,
        OSError,
        RuntimeError,
        subprocess.SubprocessError,
        zipfile.BadZipFile,
    ) as exc:
        print(f"Download stopped. {exc}")
        print("Re-run with the same dates to reuse verified partitions.")
        raise SystemExit(1)

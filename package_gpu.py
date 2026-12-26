"""Build the GPU archive from the Complete checkout without private data."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
import sys


def build(output):
    files = [
        *Path(".").glob("*.py"),
        *Path(".").glob("requirements*.txt"),
        *Path(".").glob("*.sh"),
        *Path("sentinel").glob("*.py"),
    ]
    files.extend(
        Path(f)
        for f in (
            "GPU.md",
            "ASCENSION.md",
            "ascension.json",
            "experiment.json",
            "comparison.template",
            "sentinel/lab.html",
            "sentinel/dashboard.html",
            "sentinel/seed.json.gz",
        )
    )
    for a in ("BTCUSDT", "XAUUSD"):
        d = Path("snapshots/walk") / a
        files.extend(
            d / name for name in ("frame.parquet", "minute.parquet", "manifest.json")
        )
    with ZipFile(output, "w", ZIP_DEFLATED, compresslevel=3) as z:
        for path in files:
            z.write(path, "MIDAS05/" + path.as_posix())
    print(output)


if __name__ == "__main__":
    build(sys.argv[1] if len(sys.argv) > 1 else "MIDAS_v0.5_GPU.zip")

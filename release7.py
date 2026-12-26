"""Build the source archives and a bounded, offline Lite demonstration."""

from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED
from subprocess import check_output
import argparse
from chronos import checked, read, ROOT
from migrate import sha
from import7 import FILES


def pack(out, previous):
    out.mkdir(parents=True, exist_ok=True)
    src = {
        Path(p)
        for p in check_output(["git", "ls-files"], text=True).splitlines()
        if not p.startswith(("data/", "snapshots/", "results/", "legacy/examples/"))
        and not p.endswith(".zip")
    }
    if (
        sha(previous)
        != "39a89e93a83e22f6c87e45c82433e3a2936ef0bc601bb09b02d2b1891475e493"
    ):
        raise ValueError("Use the published v0.6 Lite as historical fixture")
    lite = {
        p
        for p in src
        if p.parts[0] in ("sentinel", "evidence")
        or p.suffix == ".md"
        or str(p)
        in (
            "evo/web.py",
            "evo/__init__.py",
            "evo/portable.py",
            "chronos.py",
            "evolution.json",
            "import7.py",
            "validate7.py",
            "INSTALL_EVOLUTION.bat",
            "RUN_EVOLUTION.bat",
            "IMPORT_EVOLUTION.bat",
            "START_HERE.txt",
        )
    }
    for receipt in (ROOT / "jobs").glob("*/receipt.json"):
        d = receipt.parent
        r = checked(d.name)
        if not r["settings"]["smoke"] or r["settings"]["device"] != "cpu":
            raise ValueError("expected CPU fixtures only")
        lite.add(receipt)
        for k in read(receipt):
            if k not in FILES and k != "scout-6.json":
                raise ValueError(k)
            lite.add(d / k)
    lite.update(
        ROOT / k
        for k in [
            "registry.json",
            "queue.json",
            "summary/report.md",
            "summary/summary.csv",
            "summary/summary.json",
        ]
    )
    hashes = []
    for label, files in [
        ("Lite", lite),
        ("GPU", {p for p in src if p.parts[0] != "legacy" and p.suffix != ".bat"}),
        ("Source", src),
    ]:
        path = out / f"MIDAS_v0.7_{label}.zip"
        prefix = "MIDAS07-" + label + "/"
        with ZipFile(path, "w", ZIP_DEFLATED, compresslevel=6) as z:
            if label == "Lite":
                with ZipFile(previous) as old:
                    for k in old.namelist():
                        rel = k.split("/", 1)[1]
                        if Path(rel) not in files:
                            if Path(rel) in src:
                                z.write(rel, prefix + rel)
                            else:
                                z.writestr(prefix + rel, old.read(k))
            for p in sorted(files):
                if p.suffix in (".pt", ".ubj", ".sqlite", ".env", ".part") or (
                    p.suffix == ".parquet" and p.name != "predictions.parquet"
                ):
                    raise ValueError(p)
                z.write(p, prefix + p.as_posix())
        with ZipFile(path) as z:
            if z.testzip() or len(set(z.namelist())) != len(z.namelist()):
                raise ValueError("CRC or duplicate")
        print(path, path.stat().st_size)
        hashes.append(sha(path) + "  " + path.name)
    (out / "MIDAS_v0.7_SHA256.txt").write_text("\n".join(hashes) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("destination", type=Path)
    p.add_argument("--previous", type=Path, default=Path("../MIDAS_v0.6_Lite.zip"))
    a = p.parse_args()
    pack(a.destination, a.previous)

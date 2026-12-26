"""Build distributions from clean tracked sources and explicit local CPU fixtures."""

from pathlib import Path
import zipfile, subprocess, argparse
from lab import verify
from migrate import sha


def pack(destination):
    files = {
        Path(i)
        for i in subprocess.check_output(["git", "ls-files"], text=True).splitlines()
        if not i.endswith(".zip")
    }
    src = {
        f
        for f in files
        if f.parts[0] not in ("data", "snapshots", "results")
        and f.parts[:2] != ("legacy", "examples")
    }
    with zipfile.ZipFile("MIDAS_v0.5_Lite.zip") as z:
        lite = {Path(i.split("/", 1)[1]) for i in z.namelist() if "/runs/" not in i}
    lite.update(
        f
        for f in src
        if f.parts[0] == "sentinel"
        or f.name
        in [
            "ATLAS.md",
            "INSIGHT.md",
            "RESEARCH_FINDINGS.md",
            "audit-results.txt",
            "RUN_INSIGHT.bat",
            "monitor.py",
            "README.md",
        ]
    )
    for jid in ["543825d587b7f6", "d826d6dce4a184", "c20cf1e559dc03", "eaaae6fe41d6d7"]:
        job = Path("runs/lab/0-BTCUSDT-combined-" + jid)
        verify(job)
        lite.update(
            f
            for f in job.rglob("*")
            if f.name
            in (
                "spec.json",
                "availability.json",
                "status.json",
                "hashes.json",
                "model.json",
                "weights.npz",
                "example.json",
                "scout-lite.json",
                "progress.jsonl",
                "done.json",
                "report.json",
                "atlas.json",
            )
        )
    destination.mkdir(parents=True, exist_ok=True)
    hashes = []
    for label, include in [
        ("Lite", lite),
        ("GPU", {f for f in src if f.parts[0] != "legacy" and f.suffix != ".bat"}),
        ("Source", src),
    ]:
        p = destination / f"MIDAS_v0.6_{label}.zip"
        with zipfile.ZipFile(
            p, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6
        ) as z:
            for f in sorted(include):
                if f.suffix in (".pt", ".ubj", ".sqlite", ".parquet", ".env"):
                    raise ValueError(f)
                z.write(f, "MIDAS06-" + label + "/" + f.as_posix())
        with zipfile.ZipFile(p) as z:
            if z.testzip() is not None:
                raise ValueError("CRC failure")
        print(p, len(include), p.stat().st_size)
        hashes.append(sha(p) + "  " + p.name)
    (destination / "MIDAS_v0.6_SHA256.txt").write_text("\n".join(hashes) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("destination", type=Path)
    pack(parser.parse_args().destination)

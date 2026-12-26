"""Copy verified Evolution bundles into a separate local job per ID."""

from pathlib import Path
import argparse, hashlib, json, re, tempfile, zipfile
from chronos import ROOT

FILES = {
    "report.json",
    "trades.json",
    "dataset.json",
    "status.json",
    "spec.json",
    "progress.jsonl",
    "predictions.parquet",
    "replay.json",
    *(
        "bundle/" + n
        for n in (
            "model.json",
            "example.json",
            "weights.npz",
            "historical-row.json",
            "scout-lite.json",
        )
    ),
}


def install(archive, root=ROOT):
    jobs = root / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        if (
            len(set(z.namelist())) != len(z.namelist())
            or sum(i.file_size for i in z.infolist()) > 4 * 2**30
        ):
            raise ValueError("duplicate entries or export over 4 GiB")
        count = 0
        for filename in z.namelist():
            m = re.fullmatch(
                r"jobs/([0-9]+-[A-Za-z0-9-]+-[a-f0-9]{14})/receipt.json", filename
            )
            if not m:
                continue
            name = m[1]
            if len(name) > 110 or z.getinfo(filename).file_size > 65536:
                raise ValueError("receipt")
            raw = z.read(filename)
            hashes = json.loads(raw)
            if not FILES <= hashes.keys():
                raise ValueError("incomplete job")
            with tempfile.TemporaryDirectory(dir=root) as tmp:
                d = Path(tmp) / name
                for k, expected in hashes.items():
                    if k not in FILES and not re.fullmatch(r"scout-\d+\.json", k):
                        raise ValueError(k)
                    dst = d / k
                    dst.parent.mkdir(exist_ok=True, parents=True)
                    h = hashlib.sha256()
                    with z.open("jobs/" + name + "/" + k) as src, dst.open("xb") as out:
                        while chunk := src.read(1024**2):
                            h.update(chunk)
                            out.write(chunk)
                    if h.hexdigest() != expected:
                        raise ValueError("checksum " + k)
                if json.loads((d / "report.json").read_bytes())["id"] != name:
                    raise ValueError("report identity")
                (d / "receipt.json").write_bytes(raw)
                dst = jobs / name
                if dst.exists():
                    if (dst / "receipt.json").read_bytes() != raw:
                        raise ValueError("conflicting ID " + name)
                    for k, h in hashes.items():
                        with (dst / k).open("rb") as file:
                            if hashlib.file_digest(file, "sha256").hexdigest() != h:
                                raise ValueError("modified " + k)
                else:
                    d.rename(dst)
            count += 1
        if not count:
            raise ValueError("No completed specialist job found")
        return count


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("archive", nargs="?", default="EVOLUTION_RESULTS.zip")
    print("Verified jobs", install(p.parse_args().archive))

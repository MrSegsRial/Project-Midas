"""Verify and copy only allowlisted development snapshots or raw partitions."""

from pathlib import Path
import argparse, json, hashlib, urllib.request, zipfile, shutil

URL = "https://raw.githubusercontent.com/MrSegsRial/Project-Midas/downloads-v0.5/MIDAS_v0.5_GPU.zip"
SHA = "482f61b81599148ee6d6f7e45cffe08e9f2fd5fe5ee780cb54dcf28742387dcf"


def sha(p):
    with p.open("rb") as h:
        return hashlib.file_digest(h, "sha256").hexdigest()


def migrate(source=None, raw=False):
    manifest = json.loads(Path("migration.json").read_text())
    selected = {n: v for n, v in manifest.items() if raw or n.startswith("snapshots/")}
    missing = {}
    for n, v in selected.items():
        if Path(n).exists():
            if sha(Path(n)) != v:
                raise ValueError("Existing data differs. Use a clean directory. " + n)
        else:
            missing[n] = v
    if missing and source is None:
        if raw:
            raise ValueError(
                "pass the path to an extracted Complete release or its ZIP"
            )
        source = Path("runs/MIDAS_v0.5_GPU.zip")
        source.parent.mkdir(exist_ok=True)
        if not source.exists():
            temp = source.with_suffix(".part")
            with urllib.request.urlopen(URL, timeout=90) as r, temp.open("wb") as f:
                shutil.copyfileobj(r, f)
            if sha(temp) != SHA:
                raise ValueError("v0.5 GPU package digest mismatch")
            temp.replace(source)
        if sha(source) != SHA:
            raise ValueError("v0.5 GPU package digest mismatch")

    def copy(name, stream):
        dst = Path(name)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_suffix(".part")
        with tmp.open("wb") as f:
            shutil.copyfileobj(stream, f)
        if sha(tmp) != missing[name]:
            raise ValueError("checksum mismatch " + name)
        tmp.replace(dst)

    if missing:
        if source.is_dir():
            for n in missing:
                with (source / n).open("rb") as f:
                    copy(n, f)
        else:
            with zipfile.ZipFile(source) as z:
                for n in missing:
                    matches = [i for i in z.namelist() if i == n or i.endswith("/" + n)]
                    if len(matches) != 1:
                        raise ValueError(n)
                    with z.open(matches[0]) as f:
                        copy(n, f)
    print("Verified", len(selected), "copied", len(missing))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", nargs="?", type=Path)
    p.add_argument("--raw", action="store_true")
    a = p.parse_args()
    migrate(a.source, a.raw)

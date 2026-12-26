"""Read selected v0.6 development files, verify and stage without editing old runs."""

import argparse, shutil, json
from pathlib import Path
from migrate import migrate, sha

MANIFESTS = {
    "BTCUSDT": "8d8ae1d655329d05ed71c40199d8c0045d8f7033aa21a9fdee1517f6e818c511",
    "XAUUSD": "fb200dc96d3ccb6094e0f5c1f3964a54d9296b213f5dc8591ada04a1d77b65a5",
}


def copy_inputs(source):
    base = Path("runs/sentinel/training")
    for asset, expected in MANIFESTS.items():
        src = source / base / asset
        manifest = src / "manifest.json"
        if not manifest.is_file() and asset != "BTCUSDT":
            continue
        if sha(manifest) != expected:
            raise ValueError(
                f"{asset} differs from audited reference. Use snapshot migration and prepare offline in a new directory."
            )
        dst = base / asset
        dst.mkdir(parents=True, exist_ok=True)
        for k, h in {
            **json.loads(manifest.read_text())["files"],
            "manifest.json": expected,
        }.items():
            target = dst / k
            if target.exists():
                if sha(target) != h:
                    raise ValueError("existing file differs " + str(target))
                continue
            tmp = target.with_suffix(".part")
            shutil.copyfile(src / k, tmp)
            if sha(tmp) != h:
                raise ValueError(k)
            tmp.replace(target)
        print("Verified", asset, expected)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    a = p.parse_args()
    migrate(a.source)
    copy_inputs(a.source)

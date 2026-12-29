"""Get the public `lite` data set (12 x 18 grid, daily fields) and lay it out as a CLIMX_ROOT working directory.

Nothing is redistributed here: files come from the organisers' Hugging Face data set, at a fixed revision, and every file is checked
against its SHA-256. Usage: python -m climx_emulator.lite ROOT [--source DIR] [NAME ...]
"""

from __future__ import annotations

import argparse
import hashlib
import os
import urllib.request
from pathlib import Path

REVISION = "262ab0501be8808e909e768e489926356f6639e8"
URL = f"https://huggingface.co/datasets/isp-uv-es/ClimX/resolve/{REVISION}/lite/"
PREFIX = "NorESM2-MM_r1i1p1f1_with_forcing_subsampled_16_"
SHA256 = {
    "forcings_all": "15d7983641c96fe0505d2420aa0b7a795542693ec4d0d5bae73ddfe05320bbaf",
    "hist_train_1850_1931": "97abc237a69b29ffb0bc6972135cc7fc0e8db44a8a73ddfd88debb47c2d221e9",
    "hist_train_1932_2014": "a2d081422f876def6f4bc5607884f4d89681523e337fc3a903872903efebbebf",
    "test_forcings_ssp245": "0a269af082d18d68ee7934618b80218144054b4f5a3c8fbf1fb89e858d5af520",
    "train_ssp126": "f72d48861e15b82df6d38bd9b3eae4555fd4399fdc006ee540313315cb4258da",
    "train_ssp370": "6b765ae7cfa09fffa0a3bfa9d950f6529ad43609f3dbe25615d5f61db506c80d",
    "train_ssp585": "225fd09573a9816acf331c79193d594596b51c4e0de39d5f3d3bbe769d240cd5",
}


def sha256(path: Path) -> str:
    with open(path, "rb") as fh:
        return hashlib.file_digest(fh, "sha256").hexdigest()


def fetch(root: Path, names: list[str], source: Path | None = None) -> None:
    """Put the named files in <root>/data/lite (linked from `source` if given, else downloaded), checked by SHA-256."""
    folder = root / "data/lite"
    folder.mkdir(parents=True, exist_ok=True)
    for name in names:
        path = folder / f"{PREFIX}{name}.nc"
        if not path.exists():
            if source is not None:
                path.unlink(missing_ok=True)  # dangling link left by a moved source folder
                path.symlink_to((source / path.name).resolve(strict=True))
            else:
                print(f"downloading {path.name}", flush=True)
                part = path.with_suffix(".part")
                urllib.request.urlretrieve(URL + path.name, part)
                part.rename(path)
        if sha256(path) != SHA256[name]:
            raise SystemExit(f"wrong SHA-256 for {path}: delete it and try again")
    full = root / "data/full"  # the chain reads data/full: on this grid it is the same folder
    if not full.exists():
        full.symlink_to("lite")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("root", type=Path)
    p.add_argument("names", nargs="*", default=list(SHA256), help="default: all seven files (675 MB)")
    p.add_argument("--source", type=Path, default=os.environ.get("CLIMX_LITE_DIR") or None)
    a = p.parse_args()
    fetch(a.root, a.names, a.source)


if __name__ == "__main__":
    main()

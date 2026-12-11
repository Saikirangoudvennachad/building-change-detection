"""Download LEVIR-CD (Chen & Shi, 2020) and arrange it as data/LEVIR-CD/{train,val,test}/{A,B,label}.

Source
------
The authors' page (https://justchenhao.github.io/LEVIR/) no longer links a direct
download. This script uses the Hugging Face mirror that TorchGeo's ``LEVIRCD``
loader downloads from, pinned to the same commit and verified with the same MD5
checksums (torchgeo/datasets/levircd.py).

Terms of use (from the authors' page)
-------------------------------------
"All images and annotations in LEVIR-CD can only be used for academic purposes,
but are prohibited for any commercial use." The images come from Google Earth and
must respect the Google Earth terms of use. Cite: Chen, H.; Shi, Z. Remote Sensing
2020, 12(10), 1662. https://doi.org/10.3390/rs12101662

Run with --accept-terms to confirm you agree to these terms.

Usage:
    uv run python scripts/download_levircd.py --accept-terms [--root data]
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath

MIRROR = (
    "https://huggingface.co/datasets/satellite-image-deep-learning/LEVIR-CD/"
    "resolve/6a6bb0a5b389403d81c05e33bf08bc0b9e5f13a6"
)
SPLITS = {
    "train": {"md5": "a638e71f480628652dea78d8544307e4", "count": 445},
    "val": {"md5": "f7b857978524f9aa8c3bf7f94e3047a4", "count": 64},
    "test": {"md5": "07d5dd89e46f5c1359e2eca746989ed9", "count": 128},
}
SUBDIRS = ("A", "B", "label")


def md5sum(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def download(url: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    with urllib.request.urlopen(url) as resp, tmp.open("wb") as out:
        total = int(resp.headers.get("Content-Length", 0))
        done = 0
        while block := resp.read(1 << 20):
            out.write(block)
            done += len(block)
            if total:
                print(f"\r  {dest.name}: {done / 1e6:7.1f} / {total / 1e6:.1f} MB", end="", flush=True)
    print()
    tmp.rename(dest)


def safe_extract(zip_path: Path, out_dir: Path) -> None:
    """Extract only .png members, refusing absolute paths and '..' (zip-slip)."""
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            name = PurePosixPath(info.filename)
            if info.is_dir() or name.suffix.lower() != ".png":
                continue
            if name.is_absolute() or ".." in name.parts:
                raise RuntimeError(f"unsafe path in archive: {info.filename}")
            target = out_dir.joinpath(*name.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, target.open("wb") as dst:
                shutil.copyfileobj(src, dst)


def arrange(extract_dir: Path, split: str, dataset_dir: Path) -> int:
    """Move <...>/{A,B,label}/<split>_*.png into dataset_dir/<split>/{A,B,label}/."""
    counts = {}
    for sub in SUBDIRS:
        files = sorted(p for p in extract_dir.rglob("*.png") if p.parent.name == sub)
        dest = dataset_dir / split / sub
        dest.mkdir(parents=True, exist_ok=True)
        for p in files:
            shutil.move(str(p), dest / p.name)
        counts[sub] = len(list(dest.glob("*.png")))
    if len(set(counts.values())) != 1:
        raise RuntimeError(f"{split}: mismatched file counts {counts}")
    names = [sorted(p.name for p in (dataset_dir / split / s).glob("*.png")) for s in SUBDIRS]
    if not (names[0] == names[1] == names[2]):
        raise RuntimeError(f"{split}: A/B/label file names do not match")
    return counts["A"]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("data"))
    ap.add_argument("--accept-terms", action="store_true", help="confirm academic, non-commercial use")
    ap.add_argument("--keep-zips", action="store_true")
    args = ap.parse_args()

    if not args.accept_terms:
        print(__doc__.split("Usage:")[0])
        print("Refusing to download without --accept-terms.")
        return 2

    dataset_dir = args.root / "LEVIR-CD"
    raw_dir = args.root / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    for split, meta in SPLITS.items():
        if (dataset_dir / split / "A").is_dir() and len(list((dataset_dir / split / "A").glob("*.png"))) == meta["count"]:
            print(f"{split}: already present, skipping")
            continue
        zip_path = raw_dir / f"{split}.zip"
        if not zip_path.exists() or md5sum(zip_path) != meta["md5"]:
            print(f"{split}: downloading")
            download(f"{MIRROR}/{split}.zip", zip_path)
        digest = md5sum(zip_path)
        if digest != meta["md5"]:
            raise RuntimeError(f"{split}.zip MD5 {digest} != expected {meta['md5']}")
        print(f"{split}: MD5 ok, extracting")
        extract_dir = raw_dir / f"extract_{split}"
        shutil.rmtree(extract_dir, ignore_errors=True)
        extract_dir.mkdir()
        safe_extract(zip_path, extract_dir)
        n = arrange(extract_dir, split, dataset_dir)
        shutil.rmtree(extract_dir)
        if n != meta["count"]:
            raise RuntimeError(f"{split}: found {n} pairs, expected {meta['count']}")
        print(f"{split}: {n} image pairs")
        if not args.keep_zips:
            zip_path.unlink()

    print(f"Done: {dataset_dir.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

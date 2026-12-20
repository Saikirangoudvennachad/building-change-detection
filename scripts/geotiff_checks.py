"""Checks of the GeoTIFF path on LEVIR-CD test images (local data, nothing here is committed).

    uv run python scripts/geotiff_checks.py parity   # masks == C++ masks on the 128 test pairs, blocks 1024 and 256
    uv run python scripts/geotiff_checks.py memory   # peak memory of `bcd detect` on 1024^2 .. 8192^2 mosaics

LEVIR-CD PNGs carry no georeferencing, so each image is written as a GeoTIFF on an arbitrary UTM 14N grid
(0.5 m pixels, lossless DEFLATE). parity: the GeoTIFF path's raw mask (before polygon cleanup) must equal
<reference>/cpp_masks/*.png from scripts/cpp_parity.py. memory: test pairs (sorted by name) tiled into square
mosaics; each size runs `bcd detect` in a fresh process and records its peak resident memory.
Outputs: exports/geotiff_checks/{parity,memory}.json.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.transform import from_origin

from bcd import geo
from bcd.infer import Predictor

OUT = Path("exports/geotiff_checks")
CRS = "EPSG:32614"


def write_geotiff(path: Path, img: np.ndarray, x0: float = 620000.0, y0: float = 3350000.0) -> Path:
    h, w, _ = img.shape
    with rasterio.open(path, "w", driver="GTiff", height=h, width=w, count=3, dtype="uint8", crs=CRS,
                       transform=from_origin(x0, y0, 0.5, 0.5), compress="deflate", tiled=True,
                       blockxsize=256, blockysize=256) as dst:
        dst.write(img.transpose(2, 0, 1))
    return path


def rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def parity(args) -> dict:
    split = args.data / "test"
    names = sorted(f.name for f in (split / "A").iterdir() if f.suffix == ".png")
    p = Predictor(args.model)
    tmp = OUT / "tmp"
    tmp.mkdir(parents=True, exist_ok=True)
    result = {"model_version": p.version, "pairs": len(names), "blocks": {}}
    for block in (1024, 256):
        differ, pairs = 0, []
        for name in names:
            a = write_geotiff(tmp / "a.tif", rgb(split / "A" / name))
            b = write_geotiff(tmp / "b.tif", rgb(split / "B" / name))
            with rasterio.open(a) as ra, rasterio.open(b) as rb:
                geo.check_pair(ra, rb)
                mask, _ = geo.predict_windows(ra, rb, p, block=block)
            ref = np.asarray(Image.open(args.reference / "cpp_masks" / name)) > 0
            d = int((mask != ref).sum())
            differ += d
            if d:
                pairs.append(name)
        result["blocks"][str(block)] = {"pixels_compared": len(names) * 1024 * 1024, "pixels_differing": differ,
                                        "pairs_differing": pairs}
        print(block, differ, flush=True)
    return result


def memory(args) -> dict:
    split = args.data / "test"
    names = sorted(f.name for f in (split / "A").iterdir() if f.suffix == ".png")
    runs = []
    for n in args.mosaic:
        d = OUT / f"mosaic_{n}"
        d.mkdir(parents=True, exist_ok=True)
        for side in ("A", "B"):
            path = d / f"{side}.tif"
            if not path.exists():
                rows = [np.concatenate([rgb(split / side / names[(r * n + c) % len(names)]) for c in range(n)], 1)
                        for r in range(n)]
                write_geotiff(path, np.concatenate(rows, 0))
        cmd = [sys.executable, "-m", "bcd.cli", "detect", str(d / "A.tif"), str(d / "B.tif"),
               "-o", str(d / "changes.geojson"), "--model", str(args.model), "--block", str(args.block)]
        out = subprocess.run(cmd, check=True, capture_output=True, text=True).stdout.strip().splitlines()[-1]
        s = json.loads(out)
        runs.append({"side_px": 1024 * n, "megapixels": round((1024 * n) ** 2 / 1e6, 2), "block": args.block,
                     "peak_rss_mb": s["peak_rss_mb"], "buildings": s["buildings"], "seconds": s["seconds"]})
        print(runs[-1], flush=True)
    return {"command": " ".join(cmd[:1] + ["-m", "bcd.cli", "detect", "A.tif", "B.tif", "-o", "changes.geojson",
                                          "--model", str(args.model), "--block", str(args.block)]),
            "runs": runs}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("check", choices=["parity", "memory"])
    ap.add_argument("--model", type=Path, default=Path("exports/siamese_unet/int8_static/model.onnx"))
    ap.add_argument("--reference", type=Path, default=Path("exports/siamese_unet/int8_static"))
    ap.add_argument("--data", type=Path, default=Path("data/LEVIR-CD"))
    ap.add_argument("--mosaic", type=int, nargs="+", default=[1, 2, 4, 8], help="mosaic side in test images")
    ap.add_argument("--block", type=int, default=1024)
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    res = parity(args) if args.check == "parity" else memory(args)
    (OUT / f"{args.check}.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()

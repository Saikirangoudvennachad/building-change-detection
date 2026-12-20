"""Command line: building changes between two GeoTIFFs.

    uv run bcd detect BEFORE.tif AFTER.tif -o changes.geojson [--model PATH] [--mask-out mask.tif] [--match-histogram]

No model is shipped with this repository: train and export your own (see the README quick start). The
default model path is $BCD_MODEL, else exports/siamese_unet/int8_static/model.onnx; its threshold is read
from threshold.json next to it.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path

DEFAULT_MODEL = Path("exports/siamese_unet/int8_static/model.onnx")


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far (ru_maxrss is bytes on macOS, kilobytes on Linux)."""
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return r / 2**20 if sys.platform == "darwin" else r / 2**10


def detect_cmd(args: argparse.Namespace) -> int:
    import rasterio

    from bcd.geo import GeoInputError, detect, write_mask
    from bcd.infer import Predictor
    from bcd.polygons import DEFAULT_CLEANUP

    model = Path(args.model or os.environ.get("BCD_MODEL") or DEFAULT_MODEL)
    if not model.exists():
        print(f"error: no model at {model}. No weights are shipped with this repository; train and export "
              "one first (README, Quick start), or pass --model.", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    predictor = Predictor(model, threads=args.threads)
    cleanup = DEFAULT_CLEANUP
    try:
        with rasterio.open(args.before) as a, rasterio.open(args.after) as b:
            res = detect(a, b, predictor, cleanup, block=args.block, match_histogram=args.match_histogram)
    except GeoInputError as e:
        print(f"error ({e.reason}): {e.detail}", file=sys.stderr)
        return 2
    for w in res.info.warnings:
        print(f"warning: {w}", file=sys.stderr)
    Path(args.output).write_text(json.dumps(res.geojson, separators=(",", ":")))
    if args.mask_out:
        write_mask(args.mask_out, res.mask, res.info)
    md = res.geojson["metadata"]
    summary = {
        "buildings": md["buildings"], "total_area_m2": md["total_area_m2"],
        "size": [res.info.width, res.info.height], "pixel_size_m": md["pixel_size_m"],
        "source_crs": md["source_crs"], "area_crs": md["area_crs"], "model_version": md["model_version"],
        "match_histogram": args.match_histogram, "seconds": round(time.perf_counter() - t0, 2), "peak_rss_mb": round(peak_rss_mb(), 1),
        "output": str(args.output),
    }
    print(json.dumps(summary))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="bcd", description="Building change detection")
    sub = ap.add_subparsers(dest="command", required=True)
    d = sub.add_parser("detect", help="building changes between two GeoTIFFs -> EPSG:4326 GeoJSON",
                       description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    d.add_argument("before", type=Path)
    d.add_argument("after", type=Path)
    d.add_argument("-o", "--output", type=Path, required=True, help="output GeoJSON")
    d.add_argument("--model", type=Path, help="model.onnx (threshold.json next to it)")
    d.add_argument("--mask-out", type=Path, help="also write the change mask as a GeoTIFF (source grid)")
    d.add_argument("--threads", type=int, default=0, help="onnxruntime threads (0 = its default)")
    d.add_argument("--match-histogram", action="store_true",
                   help="match each image's colour histogram to LEVIR-CD train first (for imagery such as NAIP; "
                        "lowers clean LEVIR-CD val F1, so off by default)")
    d.add_argument("--block", type=int, default=1024, help="pixels per side read and run at once (multiple of 256)")
    d.set_defaults(func=detect_cmd)
    args = ap.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())

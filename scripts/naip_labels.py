"""Hand-labelled NAIP boxes: imagery, box selection, label-tool images, and (after labelling) detection + scoring.

    uv run python scripts/naip_labels.py fetch    # exports/naip_labels/<area>/{before,after}.tif (same method as the demo)
    uv run python scripts/naip_labels.py boxes    # docs/naip-labels/boxes.json + scripts/label_tool/boxes/*.png
    # ... label with scripts/label_tool (docs/naip-labels/protocol.md) ...
    uv run python scripts/naip_labels.py detect --labels-done   # all three INT8 models on both areas
    uv run python scripts/naip_labels.py score                  # docs/naip-labels/results.json (once)

Box rule (fixed in docs/naip-labels/protocol.md before labelling):
- each 1024 m area is cut into a 4 x 4 grid of 250 m boxes (500 x 500 px), centred, so a 24 px border is unused;
- change score of a box = mean |z_after - z_before| over its pixels, where z is luma
  (0.299 R + 0.587 G + 0.114 B) standardised over the whole area, separately for each image;
- eligible boxes ("the later image visibly differs") = the 8 boxes per area with the highest change score
  (score >= the area's median; ties kept);
- two boxes per area are drawn from the eligible ones with random.Random(42).sample over the box ids in sorted
  order, areas in the order of LABEL_AREAS.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import transform_bounds, transform_geom
from shapely.geometry import shape

sys.path.insert(0, str(Path(__file__).parent))
import naip_demo as nd

LABEL_AREAS = {
    "celina_tx": {"lon": -96.8002, "lat": 33.3009, "years": [2018, 2022]},
    "iowa_colony_tx": {"lon": -95.3859, "lat": 29.4931, "years": [2018, 2022]},
}
RAW = Path("exports/naip_labels")
DOCS = Path("docs/naip-labels")
TOOL = Path("scripts/label_tool/boxes")
GRID, BOX_PX, MARGIN_PX, SEED = 4, 500, 40, 42
MODELS = {
    "unet": ("Phase 1 U-Net", "exports/siamese_unet/int8_static/model.onnx"),
    "unet_robust": ("Robust U-Net", "exports/siamese_unet_robust/int8_static/model.onnx"),
    "segformer": ("SegFormer-B0", "exports/segformer_b0/int8_static/model.onnx"),
}


def _luma_z(path: Path) -> np.ndarray:
    with rasterio.open(path) as ds:
        x = ds.read().astype(np.float64)
    y = 0.299 * x[0] + 0.587 * x[1] + 0.114 * x[2]
    return (y - y.mean()) / y.std()


def fetch(args) -> None:
    nd.fetch(list(LABEL_AREAS), nd.PIXEL_M, nd.AREA_PX, raw=RAW, areas=LABEL_AREAS)


def boxes(args) -> None:
    out = DOCS / "boxes.json"
    if out.exists() and not args.force:
        raise SystemExit(f"{out} exists: the boxes are fixed. Delete it only if no labels were made yet.")
    rng = random.Random(SEED)
    border = (nd.AREA_PX - GRID * BOX_PX) // 2
    areas, chosen = {}, []
    for area in LABEL_AREAS:
        d = RAW / area
        diff = np.abs(_luma_z(d / "after.tif") - _luma_z(d / "before.tif"))
        with rasterio.open(d / "after.tif") as ds:
            crs, tr = ds.crs, ds.transform
        scores = {}
        for r in range(GRID):
            for c in range(GRID):
                r0, c0 = border + r * BOX_PX, border + c * BOX_PX
                scores[f"{area}_r{r}c{c}"] = (r0, c0, float(diff[r0:r0 + BOX_PX, c0:c0 + BOX_PX].mean()))
        med = statistics.median(s for *_, s in scores.values())
        eligible = sorted(k for k, (*_, s) in scores.items() if s >= med)
        pick = sorted(rng.sample(eligible, 2))
        src = json.loads((d / "source.json").read_text())
        areas[area] = {"crs": str(crs), "pixel_size_m": nd.PIXEL_M, "size_px": nd.AREA_PX,
                       "transform": list(tr)[:6], "source": src,
                       "change_scores": {k: round(s, 4) for k, (*_, s) in scores.items()},
                       "median_score": round(med, 4), "eligible": eligible, "chosen": pick}
        for k in pick:
            r0, c0, s = scores[k]
            minx, maxy = tr * (c0, r0)
            maxx, miny = tr * (c0 + BOX_PX, r0 + BOX_PX)
            chosen.append({"id": k, "area": area, "crs": str(crs), "window_px": [c0, r0, BOX_PX, BOX_PX],
                           "bounds": [minx, miny, maxx, maxy],
                           "bounds_lonlat": [round(v, 6) for v in transform_bounds(crs, "EPSG:4326", minx, miny,
                                                                                   maxx, maxy)],
                           "change_score": round(s, 4),
                           "years": [src["years"][s_]["year"] for s_ in ("before", "after")]})
    DOCS.mkdir(parents=True, exist_ok=True)
    rule = ("4 x 4 grid of 500 px (250 m) boxes per area, centred; change score = mean |z_after - z_before| of "
            "area-standardised luma; eligible = score >= area median; 2 per area by random.Random(42).sample "
            "over sorted eligible ids, areas in order " + ", ".join(LABEL_AREAS))
    out.write_text(json.dumps({"rule": rule, "seed": SEED, "boxes": chosen, "areas": areas}, indent=2) + "\n")
    print(json.dumps([{k: b[k] for k in ("id", "bounds_lonlat", "change_score")} for b in chosen], indent=1))
    tool_images()


def tool_images() -> None:
    """Crops for the label tool: the box plus up to MARGIN_PX of context on each side (inside the area)."""
    TOOL.mkdir(parents=True, exist_ok=True)
    meta = []
    for b in json.loads((DOCS / "boxes.json").read_text())["boxes"]:
        c0, r0, w, h = b["window_px"]
        x0, y0 = max(0, c0 - MARGIN_PX), max(0, r0 - MARGIN_PX)
        x1, y1 = min(nd.AREA_PX, c0 + w + MARGIN_PX), min(nd.AREA_PX, r0 + h + MARGIN_PX)
        for side in ("before", "after"):
            with rasterio.open(RAW / b["area"] / f"{side}.tif") as ds:
                img = ds.read(window=((y0, y1), (x0, x1))).transpose(1, 2, 0)
            Image.fromarray(img).save(TOOL / f"{b['id']}_{side}.png")
        meta.append({"id": b["id"], "area": b["area"], "years": b["years"], "pixel_size_m": nd.PIXEL_M,
                     "crop_origin_px": [x0, y0], "crop_size_px": [x1 - x0, y1 - y0],
                     "box_px_in_crop": [c0 - x0, r0 - y0, w, h]})
    (TOOL / "boxes.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(sorted(p.name for p in TOOL.iterdir()))


def _boxes() -> list[dict]:
    return json.loads((DOCS / "boxes.json").read_text())["boxes"]


def detect(args) -> None:
    if not args.labels_done:
        raise SystemExit("Models run on these areas only after the labels are done (pass --labels-done).")
    missing = [b["id"] for b in _boxes() if not (DOCS / "raw" / f"{b['id']}.geojson").exists()]
    if missing:
        raise SystemExit(f"no saved labels for {missing}")
    from bcd import geo
    from bcd.infer import Predictor
    from bcd.polygons import DEFAULT_CLEANUP

    for key, (_, path) in MODELS.items():
        p = Predictor(path)
        for area in LABEL_AREAS:
            d = RAW / area
            with rasterio.open(d / "before.tif") as a, rasterio.open(d / "after.tif") as b:
                res = geo.detect(a, b, p, DEFAULT_CLEANUP)
            out = RAW / area / f"{key}.geojson"
            out.write_text(json.dumps(res.geojson, separators=(",", ":")))
            print(key, area, p.threshold, len(res.geojson["features"]), flush=True)


def score(args) -> None:
    from bcd.pointscore import Counts, score_box

    out = DOCS / "results.json"
    if out.exists():
        raise SystemExit(f"{out} exists: the boxes are scored once.")
    rows, pooled = [], {}
    for key, (title, path) in MODELS.items():
        thr = json.loads(Path(path).with_name("threshold.json").read_text())["threshold"]
        total = Counts()
        for b in _boxes():
            labels = json.loads((DOCS / "raw" / f"{b['id']}.geojson").read_text())
            pts = []
            for f in labels["features"]:
                g = shape(transform_geom("EPSG:4326", b["crs"], f["geometry"]))
                pts.append((g.x, g.y, bool(f["properties"]["sure"])))
            gj = json.loads((RAW / b["area"] / f"{key}.geojson").read_text())
            polys = [shape(transform_geom("EPSG:4326", b["crs"], f["geometry"])) for f in gj["features"]]
            c = score_box(tuple(b["bounds"]), pts, polys)
            total = total + c
            rows.append({"model": key, "title": title, "threshold": thr, "box": b["id"], **c.metrics()})
        pooled[key] = {"title": title, "threshold": thr, **total.metrics()}
    out.write_text(json.dumps({"protocol": "docs/naip-labels/protocol.md", "n_boxes": len(_boxes()),
                               "per_box": rows, "pooled": pooled}, indent=2) + "\n")
    for k, v in pooled.items():
        print(k, {m: v[m] for m in ("recall", "precision", "f1", "houses_per_correct_polygon")})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["fetch", "boxes", "tool-images", "detect", "score"])
    ap.add_argument("--force", action="store_true", help="boxes: overwrite boxes.json (only before labelling)")
    ap.add_argument("--labels-done", action="store_true", help="detect: confirm the labels are finished")
    args = ap.parse_args()
    {"fetch": fetch, "boxes": boxes, "tool-images": lambda a: tool_images(), "detect": detect,
     "score": score}[args.step](args)


if __name__ == "__main__":
    main()

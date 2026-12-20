"""NAIP demo areas: every INT8 static model, with and without --match-histogram, plus the OSM precision proxy.

    uv run python scripts/naip_compare.py run       # exports/naip_compare/<area>/<model>_<match>.geojson + results.json
    uv run python scripts/naip_compare.py figures   # docs/robustness/naip_<area>.jpg
    uv run python scripts/naip_compare.py hero      # docs/robustness/princeton_hero.jpg and princeton_zoom.jpg

OSM precision proxy (fixed in docs/robustness.md before use): the share of predicted polygons that do not
intersect any current OSM building footprint buffered by 2 m. Current OSM = the Overpass snapshot from
scripts/osm_check.py fetch (exports/osm/<area>_now.json; date in docs/osm/counts.json). It is a proxy only:
unmapped or demolished buildings make correct polygons look wrong, and polygons on unchanged buildings look
right. Secondary column: polygons touching a building already in OSM at the before-image date (likely alarms on
unchanged buildings); only meaningful where OSM was mapped then (Manor: 186, Hutto: 0, Princeton: 2).
OSM (c) OpenStreetMap contributors, ODbL 1.0.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import rasterio
import shapely
from PIL import Image
from rasterio.warp import transform_geom
from shapely.geometry import mapping, shape

sys.path.insert(0, str(Path(__file__).parent))
import naip_demo as nd
import osm_check

from bcd import geo
from bcd.infer import Predictor
from bcd.polygons import DEFAULT_CLEANUP

MODELS = {
    "unet": ("U-Net (Phase 1)", "exports/siamese_unet/int8_static/model.onnx"),
    "unet_robust": ("Robust U-Net", "exports/siamese_unet_robust/int8_static/model.onnx"),
    "segformer": ("SegFormer-B0", "exports/segformer_b0/int8_static/model.onnx"),
}
OUT = Path("exports/naip_compare")
FIG = Path("docs/robustness")
OSM_BUFFER_M = 2.0


def osm_footprints(area: str, crs, when: str = "now") -> list:
    snap = json.loads((osm_check.OUT / f"{area}_{when}.json").read_text())
    polys = osm_check.polygons(snap).values()
    return [shape(transform_geom("EPSG:4326", crs, mapping(p))).buffer(OSM_BUFFER_M) for p in polys]


def run(args) -> None:
    rows = []
    for key, (title, path) in MODELS.items():
        p = Predictor(path)
        for area in nd.AREAS:
            d = nd.RAW / area
            with rasterio.open(d / "after.tif") as ds:
                crs = ds.crs
            tree_polys = osm_footprints(area, crs)
            tree = shapely.STRtree(tree_polys)
            before_polys = osm_footprints(area, crs, "before")
            before_tree = shapely.STRtree(before_polys)
            for match in (False, True):
                with rasterio.open(d / "before.tif") as a, rasterio.open(d / "after.tif") as b:
                    res = geo.detect(a, b, p, DEFAULT_CLEANUP, match_histogram=match)
                out = OUT / area / f"{key}_{'matched' if match else 'plain'}.geojson"
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_text(json.dumps(res.geojson, separators=(",", ":")))
                preds = [shape(transform_geom("EPSG:4326", crs, f["geometry"])) for f in res.geojson["features"]]
                touching = sum(1 for g in preds if len(tree.query(g, predicate="intersects")) > 0)
                on_old = sum(1 for g in preds if len(before_tree.query(g, predicate="intersects")) > 0)
                n = len(preds)
                rows.append({"model": key, "title": title, "model_version": p.version, "threshold": p.threshold,
                             "area": area, "match_histogram": match, "polygons": n,
                             "total_area_m2": res.geojson["metadata"]["total_area_m2"],
                             "osm_buildings_now": len(tree_polys), "polygons_touching_osm": touching,
                             "share_not_touching_osm": None if n == 0 else round(1 - touching / n, 3),
                             "osm_buildings_before_date": len(before_polys),
                             "polygons_touching_osm_before_date": on_old})
                print(rows[-1], flush=True)
    counts = json.loads((osm_check.DOCS / "counts.json").read_text())
    res = {"osm_snapshot": {a: counts["areas"][a]["dates"]["now"] for a in nd.AREAS}, "osm_buffer_m": OSM_BUFFER_M,
           "rows": rows}
    (OUT / "results.json").write_text(json.dumps(res, indent=2) + "\n")


def figures(args) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    rows = json.loads((OUT / "results.json").read_text())["rows"]
    panel, gap = 400, 6
    for area in nd.AREAS:
        d = nd.RAW / area
        with rasterio.open(d / "after.tif") as ds:
            crs, transform = ds.crs, ds.transform
            after = ds.read().transpose(1, 2, 0)
        scale = panel / after.shape[1]
        sheet = Image.new("RGB", (3 * panel + 2 * gap, 2 * panel + gap), "white")
        for r, match in enumerate((False, True)):
            for c, (key, (title, _)) in enumerate(MODELS.items()):
                gj = json.loads((OUT / area / f"{key}_{'matched' if match else 'plain'}.geojson").read_text())
                row = next(x for x in rows if x["model"] == key and x["area"] == area and x["match_histogram"] == match)
                share = "n/a" if row["share_not_touching_osm"] is None else f"{row['share_not_touching_osm']:.0%}"
                label = f"{title}{', matched' if match else ''}: {row['polygons']} ({share} off OSM)"
                im = nd._label(nd.overlay(after, gj, crs, transform, scale), label)
                sheet.paste(im, (c * (panel + gap), r * (panel + gap)))
        sheet.save(FIG / f"naip_{area}.jpg", quality=85)
    print(sorted(p.name for p in FIG.iterdir()))


def hero(args, area: str = "princeton_tx", panel: int = 512, gap: int = 6) -> None:
    """README image: NAIP before | after | each model's plain polygons; plus a full-resolution close-up of the
    robust U-Net next to SegFormer at the area's zoom box."""
    d = nd.RAW / area
    src = json.loads((d / "source.json").read_text())
    years = [src["years"][k]["year"] for k in ("before", "after")]
    with rasterio.open(d / "after.tif") as ds:
        crs, transform = ds.crs, ds.transform
    before, after = nd._rgb(d / "before.tif"), nd._rgb(d / "after.tif")
    gjs = {k: json.loads((OUT / area / f"{k}_plain.geojson").read_text()) for k in MODELS}
    panels = [nd._label(Image.fromarray(x).resize((panel, panel), Image.LANCZOS), f"NAIP {y}")
              for x, y in zip((before, after), years, strict=True)]
    panels += [nd._label(nd.overlay(after, gjs[k], crs, transform, panel / after.shape[1]),
                         f"{title}: {len(gjs[k]['features'])}") for k, (title, _) in MODELS.items()]
    strip = Image.new("RGB", (len(panels) * panel + (len(panels) - 1) * gap, panel), "white")
    for i, im in enumerate(panels):
        strip.paste(im, (i * (panel + gap), 0))
    FIG.mkdir(parents=True, exist_ok=True)
    strip.save(FIG / "princeton_hero.jpg", quality=85)
    r0, c0 = nd.AREAS[area]["zoom"]
    box = (c0, r0, c0 + 700, r0 + 700)
    crops = [nd._label(nd.overlay(after, gjs[k], crs, transform, 1.0).crop(box), MODELS[k][0])
             for k in ("unet_robust", "segformer")]
    z = Image.new("RGB", (1400 + gap, 700), "white")
    z.paste(crops[0], (0, 0))
    z.paste(crops[1], (700 + gap, 0))
    z.save(FIG / "princeton_zoom.jpg", quality=85)
    print({p.name: p.stat().st_size for p in sorted(FIG.iterdir())})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["run", "figures", "hero"])
    args = ap.parse_args()
    {"run": run, "figures": figures, "hero": hero}[args.step](args)


if __name__ == "__main__":
    main()

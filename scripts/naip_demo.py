"""Real-imagery demo: NAIP aerial imagery (USDA, public domain) from the Microsoft Planetary Computer.

    uv run python scripts/naip_demo.py fetch    # STAC search + read -> exports/naip/<area>/{before,after}.tif
    uv run python scripts/naip_demo.py detect   # `bcd detect` with the U-Net and the SegFormer INT8 static models
    uv run python scripts/naip_demo.py render   # previews + GeoJSON copies -> docs/demo/<area>/
    uv run python scripts/naip_demo.py check    # RFC 7946 checks of the GeoJSON files in docs/demo/
    uv run python scripts/naip_demo.py social   # docs/social-preview.jpg (1280 x 640, for the GitHub repo card)

Source: the Planetary Computer STAC API (collection "naip"). Reading needs a short-lived read token from its
public SAS endpoint: free and anonymous, no account and no requester-pays bucket.

Grid: NAIP comes as 4-band (R, G, B, NIR) cloud-optimised GeoTIFFs at 0.6 m in NAD83 / UTM. Both years are
resampled with bilinear interpolation onto one grid: the CRS of the "before" item, 0.5 m pixels (the model's
training resolution, LEVIR-CD), origin snapped to whole metres, AREA_PX x AREA_PX pixels centred on the
area's point. Bands 1-3 (RGB) only. Where an area crosses item edges, the items of one year are mosaicked
(the first item with data at a pixel wins). Item ids and dates are recorded in source.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import httpx
import numpy as np
import rasterio
from PIL import Image, ImageDraw, ImageFont
from rasterio.enums import Resampling
from rasterio.transform import from_origin
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform as warp_points
from rasterio.warp import transform_bounds

STAC = "https://planetarycomputer.microsoft.com/api/stac/v1/search"
SAS = "https://planetarycomputer.microsoft.com/api/sas/v1/token/naip"
RAW = Path("exports/naip")
DOCS = Path("docs/demo")
PIXEL_M = 0.5
AREA_PX = 2048  # 1024 m x 1024 m = 1.05 km2

# Areas: centre point (lon, lat) and the two NAIP years. Picked by looking at 2018 vs 2022 previews for
# visible new construction; see the README for what the model found there.
AREAS = {
    "hutto_tx": {"lon": -97.5330, "lat": 30.5363, "years": [2018, 2022]},
    "manor_tx": {"lon": -97.5333, "lat": 30.3440, "years": [2018, 2022]},
    # zoom: top-left (row, col) of a full-resolution 700 x 700 px close-up written by render
    "princeton_tx": {"lon": -96.5093, "lat": 33.1697, "years": [2018, 2022], "zoom": [700, 900]},
}


def items(bbox: list[float], year: int) -> list[dict]:
    body = {"collections": ["naip"], "bbox": bbox, "datetime": f"{year}-01-01/{year}-12-31", "limit": 100}
    feats = httpx.post(STAC, json=body, timeout=60).raise_for_status().json()["features"]
    return sorted(feats, key=lambda f: f["id"])


def read_mosaic(feats: list[dict], token: str, crs, transform, n: int, resampling: str = "bilinear") -> np.ndarray:
    out = np.zeros((3, n, n), np.uint8)
    filled = np.zeros((n, n), bool)
    for f in feats:
        with rasterio.open(f"{f['assets']['image']['href']}?{token}") as ds, \
                WarpedVRT(ds, crs=crs, transform=transform, width=n, height=n, resampling=Resampling[resampling],
                          nodata=0) as vrt:
            data = vrt.read([1, 2, 3])
            valid = vrt.read_masks(1) > 0
        take = valid & ~filled
        out[:, take] = data[:, take]
        filled |= take
    if not filled.all():
        raise RuntimeError(f"{(~filled).sum()} pixels without data")
    return out


def fetch(names: list[str], res: float, n_px: int, resampling: str = "bilinear", raw: Path | None = None,
          areas: dict | None = None) -> None:
    raw = raw or RAW
    areas = areas or AREAS
    token = httpx.get(SAS, timeout=60).raise_for_status().json()["token"]
    for name in names:
        a = areas[name]
        half_deg = (n_px * res / 2 + 100) / 111_000  # search box: the area plus a 100 m margin
        bbox = [a["lon"] - half_deg / np.cos(np.radians(a["lat"])), a["lat"] - half_deg,
                a["lon"] + half_deg / np.cos(np.radians(a["lat"])), a["lat"] + half_deg]
        by_year = {y: items(bbox, y) for y in a["years"]}
        first = by_year[a["years"][0]][0]
        crs = first["properties"].get("proj:code") or f"EPSG:{first['properties']['proj:epsg']}"
        (cx,), (cy,) = warp_points("EPSG:4326", crs, [a["lon"]], [a["lat"]])
        half = n_px * res / 2
        transform = from_origin(round(cx - half), round(cy + half), res, res)
        d = raw / name
        d.mkdir(parents=True, exist_ok=True)
        src = {"area": name, "centre_lonlat": [a["lon"], a["lat"]], "crs": crs, "pixel_size_m": res,
               "size_px": n_px, "resampling": f"{resampling}, bands 1-3, onto the grid above",
               "bounds_lonlat": [round(v, 6) for v in transform_bounds(
                   crs, "EPSG:4326", transform.c, transform.f - n_px * res, transform.c + n_px * res, transform.f)],
               "stac_api": STAC, "collection": "naip", "years": {}}
        for side, year in zip(("before", "after"), a["years"], strict=True):
            feats = by_year[year]
            img = read_mosaic(feats, token, crs, transform, n_px, resampling)
            with rasterio.open(d / f"{side}.tif", "w", driver="GTiff", height=n_px, width=n_px, count=3,
                               dtype="uint8", crs=crs, transform=transform, compress="deflate", tiled=True,
                               photometric="RGB") as dst:
                dst.write(img)
            src["years"][side] = {"year": year, "items": [
                {"id": f["id"], "datetime": f["properties"]["datetime"], "gsd": f["properties"].get("gsd")}
                for f in feats]}
            print(name, side, [f["id"] for f in feats], flush=True)
        (d / "source.json").write_text(json.dumps(src, indent=2) + "\n")


def _rgb(path: Path) -> np.ndarray:
    with rasterio.open(path) as ds:
        return ds.read().transpose(1, 2, 0)


def overlay(img: np.ndarray, geojson: dict, crs, transform, scale: float) -> Image.Image:
    """after image with the detected polygons outlined (EPSG:4326 -> source CRS -> pixels)."""
    im = Image.fromarray(img).resize((int(img.shape[1] * scale), int(img.shape[0] * scale)), Image.LANCZOS)
    draw = ImageDraw.Draw(im)
    inv = ~transform
    for f in geojson["features"]:
        for ring in f["geometry"]["coordinates"]:
            xs, ys = warp_points("EPSG:4326", crs, [p[0] for p in ring], [p[1] for p in ring])
            pts = [tuple(np.array(inv @ (x, y)) * scale) for x, y in zip(xs, ys, strict=True)]
            draw.line(pts, fill=(255, 0, 255), width=2)
    return im


MODELS = [("U-Net INT8 static (default)", "changes.geojson"), ("SegFormer-B0 INT8 static", "changes_segformer.geojson")]
MODEL_FILES = ["exports/siamese_unet/int8_static/model.onnx", "exports/segformer_b0/int8_static/model.onnx"]


def _label(im: Image.Image, text: str) -> Image.Image:
    draw = ImageDraw.Draw(im)
    font = ImageFont.load_default(size=max(12, im.width // 28))
    x0, y0, x1, y1 = draw.textbbox((6, 4), text, font=font)
    draw.rectangle((x0 - 4, y0 - 3, x1 + 4, y1 + 3), fill=(0, 0, 0))
    draw.text((6, 4), text, font=font, fill=(255, 255, 255))
    return im


def render(names: list[str], panel: int, quality: int) -> None:
    for name in names:
        d, out = RAW / name, DOCS / name
        out.mkdir(parents=True, exist_ok=True)
        src = json.loads((d / "source.json").read_text())
        with rasterio.open(d / "after.tif") as ds:
            crs, transform = ds.crs, ds.transform
        before, after = _rgb(d / "before.tif"), _rgb(d / "after.tif")
        scale = panel / before.shape[1]
        years = [src["years"][k]["year"] for k in ("before", "after")]
        panels = [_label(Image.fromarray(x).resize((panel, panel), Image.LANCZOS), f"NAIP {y}")
                  for x, y in zip((before, after), years, strict=True)]
        for title, fname in MODELS:
            gj = json.loads((d / fname).read_text())
            n = len(gj["features"])
            panels.append(_label(overlay(after, gj, crs, transform, scale), f"{title}: {n} polygons"))
            (out / fname).write_text(json.dumps(gj, separators=(",", ":")))
        gap = 6
        strip = Image.new("RGB", (len(panels) * panel + (len(panels) - 1) * gap, panel), "white")
        for i, im in enumerate(panels):
            strip.paste(im, (i * (panel + gap), 0))
        strip.save(out / "before_after_detected.jpg", quality=quality)
        (out / "source.json").write_text(json.dumps(src, indent=2) + "\n")
        (out / "runs.json").write_text((d / "runs.json").read_text())
        if "zoom" in AREAS[name]:
            r0, c0 = AREAS[name]["zoom"]
            box = (c0, r0, c0 + 700, r0 + 700)
            gj = json.loads((d / MODELS[1][1]).read_text())
            crops = [_label(Image.fromarray(before).crop(box), f"NAIP {years[0]}"),
                     _label(overlay(after, gj, crs, transform, 1.0).crop(box), f"{MODELS[1][0]}, NAIP {years[1]}")]
            z = Image.new("RGB", (1400 + gap, 700), "white")
            z.paste(crops[0], (0, 0))
            z.paste(crops[1], (700 + gap, 0))
            z.save(out / "zoom.jpg", quality=quality)
        print(name, {p.name: p.stat().st_size for p in sorted(out.iterdir())}, flush=True)


def detect(names: list[str]) -> None:
    """`bcd detect` for each model, each in a fresh process so its peak memory is its own."""
    import subprocess
    import sys

    for name in names:
        d = RAW / name
        runs = []
        for (_, fname), model in zip(MODELS, MODEL_FILES, strict=True):
            argv = ["detect", str(d / "before.tif"), str(d / "after.tif"), "-o", str(d / fname), "--model", model]
            print(name, " ".join(["bcd", *argv]), flush=True)
            out = subprocess.run([sys.executable, "-m", "bcd.cli", *argv], check=True, capture_output=True,
                                 text=True).stdout.strip().splitlines()[-1]
            runs.append({"command": " ".join(["uv run bcd", *argv]), **json.loads(out)})
            print(runs[-1], flush=True)
        (d / "runs.json").write_text(json.dumps(runs, indent=2) + "\n")


def check(names: list[str]) -> None:
    """Every file: a FeatureCollection of valid Polygons in lon/lat, closed rings, exterior counter-clockwise
    and holes clockwise (RFC 7946 section 3.1.6), inside the area's bounds."""
    from shapely.geometry import shape

    for name in names:
        bounds = json.loads((DOCS / name / "source.json").read_text())["bounds_lonlat"]
        for _, fname in MODELS:
            gj = json.loads((DOCS / name / fname).read_text())
            assert gj["type"] == "FeatureCollection"
            for f in gj["features"]:
                g = f["geometry"]
                assert f["type"] == "Feature" and g["type"] == "Polygon"
                for k, ring in enumerate(g["coordinates"]):
                    r = np.array(ring)
                    assert (r[0] == r[-1]).all() and len(r) >= 4
                    assert (r[:, 0] >= bounds[0] - 1e-5).all() and (r[:, 0] <= bounds[2] + 1e-5).all()
                    assert (r[:, 1] >= bounds[1] - 1e-5).all() and (r[:, 1] <= bounds[3] + 1e-5).all()
                    area2 = np.sum(r[:-1, 0] * r[1:, 1] - r[1:, 0] * r[:-1, 1])  # > 0: counter-clockwise
                    assert (area2 > 0) == (k == 0), (name, fname, f["id"], k)
                assert shape(g).is_valid
            print(name, fname, len(gj["features"]), "features OK", flush=True)


def social(name: str = "princeton_tx", out: Path = Path("docs/social-preview.jpg")) -> None:
    """1280 x 640 card: title, then before | after | SegFormer polygons on the area's full-resolution close-up."""
    d = RAW / name
    src = json.loads((d / "source.json").read_text())
    with rasterio.open(d / "after.tif") as ds:
        crs, transform = ds.crs, ds.transform
    before, after = _rgb(d / "before.tif"), _rgb(d / "after.tif")
    r0, c0 = AREAS[name]["zoom"]
    box = (c0, r0, c0 + 700, r0 + 700)
    gj = json.loads((d / MODELS[1][1]).read_text())
    side, gap = 400, 20
    years = [src["years"][k]["year"] for k in ("before", "after")]
    crops = [Image.fromarray(before).crop(box), Image.fromarray(after).crop(box),
             overlay(after, gj, crs, transform, 1.0).crop(box)]
    captions = [f"before (NAIP {years[0]})", f"after (NAIP {years[1]})", "detected (SegFormer-B0)"]
    card = Image.new("RGB", (1280, 640), (17, 24, 32))
    draw = ImageDraw.Draw(card)
    draw.text((gap, 34), "Building change detection", font=ImageFont.load_default(size=60), fill=(255, 255, 255))
    draw.text((gap, 112), "Two images of the same place in, new buildings out as map polygons. "
              "PyTorch, ONNX Runtime INT8, FastAPI.", font=ImageFont.load_default(size=24), fill=(190, 200, 210))
    font = ImageFont.load_default(size=22)
    for i, (im, cap) in enumerate(zip(crops, captions, strict=True)):
        x = gap + i * (side + gap)
        card.paste(im.resize((side, side), Image.LANCZOS), (x, 190))
        draw.text((x, 600), cap, font=font, fill=(220, 225, 230))
    draw.text((1280 - gap, 160), "Princeton, TX. NAIP: USDA, public domain", font=ImageFont.load_default(size=16),
              fill=(140, 150, 160), anchor="ra")
    card.save(out, quality=90)
    print(out, card.size, out.stat().st_size)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["fetch", "detect", "render", "check", "social"])
    ap.add_argument("--areas", nargs="+", default=list(AREAS))
    ap.add_argument("--res", type=float, default=PIXEL_M, help="fetch: output pixel size in metres")
    ap.add_argument("--size", type=int, default=AREA_PX, help="fetch: output side in pixels")
    ap.add_argument("--panel", type=int, default=640, help="render: preview panel side in pixels")
    ap.add_argument("--quality", type=int, default=85)
    args = ap.parse_args()
    if args.step == "fetch":
        fetch(args.areas, args.res, args.size)
    elif args.step == "detect":
        detect(args.areas)
    elif args.step == "render":
        render(args.areas, args.panel, args.quality)
    elif args.step == "check":
        check(args.areas)
    else:
        social()


if __name__ == "__main__":
    main()

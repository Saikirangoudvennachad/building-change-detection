"""Build the GitHub Pages map (site/): vendored libraries and the map data.

    uv run python scripts/build_site.py vendor   # Leaflet + fonts from pinned npm tarballs (sha512 checked) -> site/vendor/
    uv run python scripts/build_site.py data     # NAIP crops (EPSG:3857 WebP) + model outlines -> site/data/
    uv run python scripts/check_site.py          # the CI check

Display reprojection: each demo area's before/after GeoTIFF (0.5 m, NAD83 / UTM) is warped with
rasterio.warp.reproject (bilinear) to Web Mercator (EPSG:3857), WIDTH px wide over the area's 3857 bounding
box, and saved as WebP with an alpha channel for the corners outside the UTM square. Because the image is
then linear in Web Mercator, Leaflet's imageOverlay places it exactly from its corner coordinates.

Outlines: the plain (no --match-histogram) INT8 static outputs of scripts/naip_compare.py run, coordinates
rounded to 6 decimals (about 0.1 m), properties area_m2 and mean_confidence only.
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import shutil
import statistics
import sys
import tarfile
import tempfile
from pathlib import Path

import httpx
import numpy as np
import rasterio
from PIL import Image
from rasterio.warp import Resampling, calculate_default_transform, reproject, transform_bounds

sys.path.insert(0, str(Path(__file__).parent))
import naip_demo as nd

SITE = Path("site")
WIDTH = 1400
VENDOR = {
    # name: (tarball, sha512 integrity from the npm registry, {path in package: path under site/vendor/})
    "leaflet-1.9.4": ("https://registry.npmjs.org/leaflet/-/leaflet-1.9.4.tgz",
                      "sha512-nxS1ynzJOmOlHp+iL3FyWqK89GtNL8U8rvlMOsQdTTssxZwCXh8N2NB3GDQOL+YR3XnWyZAxwQixURb+FA74PA==",
                      {"dist/leaflet.js": "leaflet.js", "dist/leaflet.css": "leaflet.css", "LICENSE": "LICENSE"}),
    "atkinson-hyperlegible-5.3.1": (
        "https://registry.npmjs.org/@fontsource/atkinson-hyperlegible/-/atkinson-hyperlegible-5.3.1.tgz",
        "sha512-esxZKkqE3WrZbMCaOnuFD4wJQZAfB53M2q9KRgAKrE1lQl6ZOyLwfK7sl6Jw/ZWwRnCOF65SY4NksVCAhRXA9Q==",
        {"files/atkinson-hyperlegible-latin-400-normal.woff2": "atkinson-400.woff2",
         "files/atkinson-hyperlegible-latin-700-normal.woff2": "atkinson-700.woff2", "LICENSE": "LICENSE"}),
    "ibm-plex-mono-5.3.2": (
        "https://registry.npmjs.org/@fontsource/ibm-plex-mono/-/ibm-plex-mono-5.3.2.tgz",
        "sha512-FTiS2Eikv25AeMo5qslJhEAV4VWzREQE37VzgXCd3ekccNCGaegEhJdj+rPTvAIxNbshImF1GzOcLFQR9d6T/w==",
        {"files/ibm-plex-mono-latin-400-normal.woff2": "plex-mono-400.woff2", "LICENSE": "LICENSE"}),
}
MODELS = {  # key: (label, threshold source)
    "unet": ("Phase 1 U-Net", "exports/siamese_unet/int8_static/threshold.json"),
    "unet_robust": ("Robust U-Net", "exports/siamese_unet_robust/int8_static/threshold.json"),
    "segformer": ("SegFormer-B0", "exports/segformer_b0/int8_static/threshold.json"),
}
TITLES = {"princeton_tx": "Princeton", "hutto_tx": "Hutto", "manor_tx": "Manor"}


def vendor(args) -> None:
    out = SITE / "vendor"
    for name, (url, integrity, files) in VENDOR.items():
        data = httpx.get(url, timeout=60, follow_redirects=True).raise_for_status().content
        algo, want = integrity.split("-", 1)
        got = base64.b64encode(hashlib.new(algo, data).digest()).decode()
        if got != want:
            raise SystemExit(f"{name}: integrity mismatch")
        with tempfile.TemporaryDirectory() as tmp:
            with tarfile.open(fileobj=io.BytesIO(data)) as tf:
                tf.extractall(tmp, filter="data")
            d = out / name
            if d.exists():
                shutil.rmtree(d)
            d.mkdir(parents=True)
            for src, dst in files.items():
                shutil.copyfile(Path(tmp) / "package" / src, d / dst)
        print(name, sorted(p.name for p in d.iterdir()), flush=True)


def _webp(src: Path, dst: Path) -> list[list[float]]:
    """Warp to EPSG:3857, WIDTH px wide; returns [[south, west], [north, east]] for Leaflet."""
    with rasterio.open(src) as ds:
        left, _bottom, right, _top = transform_bounds(ds.crs, "EPSG:3857", *ds.bounds)
        res = (right - left) / WIDTH
        tr, w, h = calculate_default_transform(ds.crs, "EPSG:3857", ds.width, ds.height, *ds.bounds,
                                               resolution=res)
        img = np.zeros((3, h, w), np.uint8)
        alpha = np.zeros((h, w), np.uint8)
        reproject(ds.read(), img, src_transform=ds.transform, src_crs=ds.crs, dst_transform=tr,
                  dst_crs="EPSG:3857", resampling=Resampling.bilinear, src_nodata=None, dst_nodata=0)
        reproject(np.full((ds.height, ds.width), 255, np.uint8), alpha, src_transform=ds.transform,
                  src_crs=ds.crs, dst_transform=tr, dst_crs="EPSG:3857", resampling=Resampling.nearest,
                  dst_nodata=0)
    rgba = np.dstack([img.transpose(1, 2, 0), alpha])
    Image.fromarray(rgba, "RGBA").save(dst, "WEBP", quality=70, method=6)
    w_, s_, e_, n_ = transform_bounds("EPSG:3857", "EPSG:4326", tr.c, tr.f + tr.e * h, tr.c + tr.a * w, tr.f)
    return [[round(s_, 7), round(w_, 7)], [round(n_, 7), round(e_, 7)]]


def _round(coords):
    return [_round(c) for c in coords] if isinstance(coords[0], list) else [round(coords[0], 6), round(coords[1], 6)]


def data(args) -> None:
    out = SITE / "data"
    out.mkdir(parents=True, exist_ok=True)
    compare = json.loads(Path("exports/naip_compare/results.json").read_text())
    areas = []
    for area, title in TITLES.items():
        src = json.loads((nd.RAW / area / "source.json").read_text())
        years = [src["years"][k]["year"] for k in ("before", "after")]
        entry = {"id": area, "title": title, "years": years, "centre": src["centre_lonlat"],
                 "items": {k: [i["id"] for i in src["years"][k]["items"]] for k in ("before", "after")},
                 "images": {}, "models": {}}
        for side in ("before", "after"):
            name = f"{area}_{side}.webp"
            entry["bounds"] = _webp(nd.RAW / area / f"{side}.tif", out / name)
            entry["images"][side] = f"data/{name}"
        for key, (label, thr) in MODELS.items():
            gj = json.loads((Path("exports/naip_compare") / area / f"{key}_plain.geojson").read_text())
            feats = [{"type": "Feature", "geometry": {"type": f["geometry"]["type"],
                                                      "coordinates": _round(f["geometry"]["coordinates"])},
                      "properties": {"area_m2": f["properties"]["area_m2"],
                                     "mean_confidence": f["properties"]["mean_confidence"]}}
                     for f in gj["features"]]
            name = f"{area}_{key}.geojson"
            (out / name).write_text(json.dumps({"type": "FeatureCollection", "features": feats},
                                               separators=(",", ":")))
            row = next(r for r in compare["rows"]
                       if r["model"] == key and r["area"] == area and not r["match_histogram"])
            areas_m2 = [f["properties"]["area_m2"] for f in feats]
            confs = [f["properties"]["mean_confidence"] for f in feats if f["properties"]["mean_confidence"] is not None]
            entry["models"][key] = {
                "label": label, "file": f"data/{name}", "threshold": json.loads(Path(thr).read_text())["threshold"],
                "polygons": len(feats), "total_area_m2": round(sum(areas_m2)),
                "median_area_m2": round(statistics.median(areas_m2)) if areas_m2 else None,
                "median_confidence": round(statistics.median(confs), 3) if confs else None,
                "share_not_touching_osm": row["share_not_touching_osm"]}
        areas.append(entry)
        print(area, {k: v["polygons"] for k, v in entry["models"].items()}, flush=True)
    meta = {"osm_snapshot": compare["osm_snapshot"], "osm_buffer_m": compare["osm_buffer_m"], "areas": areas}
    (out / "areas.json").write_text(json.dumps(meta, indent=1) + "\n")
    print({p.name: p.stat().st_size for p in sorted(out.iterdir())})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["vendor", "data"])
    args = ap.parse_args()
    {"vendor": vendor, "data": data}[args.step](args)


if __name__ == "__main__":
    main()

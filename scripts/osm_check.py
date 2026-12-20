"""OpenStreetMap coverage of the new buildings in the NAIP demo areas (feasibility of a real-world check).

    uv run python scripts/osm_check.py fetch    # Overpass API snapshots at both NAIP dates and today
    uv run python scripts/osm_check.py render   # counts.json + overlays -> docs/osm/

Source: the Overpass API (overpass-api.de), keyless, with [date:...] queries for historical snapshots. A
building is a way or relation with a building=* tag, kept if it intersects the area's bounds. "New by the 2022
date" means present at the "after" NAIP date and not at the "before" date, by OSM type and id. Its footprint is
also checked against every 2018 building, so a redrawn old building is not counted as new.
OSM edit dates are not construction dates: a building can be mapped years after it was built.

OSM data (c) OpenStreetMap contributors, available under the Open Database License (ODbL 1.0).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import httpx
import rasterio
from PIL import Image, ImageDraw
from rasterio.warp import transform as warp_points
from shapely.geometry import Polygon, box

sys.path.insert(0, str(Path(__file__).parent))
import naip_demo as nd

OVERPASS = "https://overpass-api.de/api/interpreter"
OUT = Path("exports/osm")
DOCS = Path("docs/osm")
UA = {"User-Agent": "building-change-detection-osm-check/0.1"}


def query(bounds: list[float], date: str | None) -> dict:
    w, s, e, n = bounds
    hdr = f'[out:json][timeout:90]{f"[date:{json.dumps(date)}]" if date else ""};'
    q = f'{hdr}(way["building"]({s},{w},{n},{e});relation["building"]({s},{w},{n},{e}););out geom;'
    for attempt in range(8):
        r = httpx.post(OVERPASS, data={"data": q}, timeout=240, headers=UA)
        if r.status_code == 200:
            time.sleep(5)  # be gentle with the public server
            return r.json()
        print(f"  overpass {r.status_code}, retrying", flush=True)
        time.sleep(20 * (attempt + 1))
    r.raise_for_status()
    return {}


def polygons(snapshot: dict) -> dict[str, Polygon]:
    """OSM building ways as polygons (relations: outer rings only, unioned by id)."""
    out: dict[str, Polygon] = {}
    for el in snapshot["elements"]:
        rings = []
        if el["type"] == "way" and len(el.get("geometry", [])) >= 4:
            rings = [el["geometry"]]
        elif el["type"] == "relation":
            rings = [m["geometry"] for m in el.get("members", []) if m.get("role") == "outer" and len(m.get("geometry", [])) >= 4]
        for ring in rings:
            p = Polygon([(c["lon"], c["lat"]) for c in ring]).buffer(0)
            key = f"{el['type']}/{el['id']}"
            out[key] = p if key not in out else out[key].union(p)
    return out


def fetch(names: list[str]) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for name in names:
        src = json.loads((nd.DOCS / name / "source.json").read_text())
        dates = {"before": src["years"]["before"]["items"][0]["datetime"][:10] + "T00:00:00Z",
                 "after": src["years"]["after"]["items"][0]["datetime"][:10] + "T00:00:00Z", "now": None}
        for label, date in dates.items():
            snap = query(src["bounds_lonlat"], date)
            (OUT / f"{name}_{label}.json").write_text(json.dumps(snap))
            print(name, label, date, len(snap["elements"]), snap.get("osm3s", {}).get("timestamp_osm_base"), flush=True)


def render(names: list[str]) -> None:
    DOCS.mkdir(parents=True, exist_ok=True)
    counts = {"source": "Overpass API (overpass-api.de), OSM (c) OpenStreetMap contributors, ODbL 1.0", "areas": {}}
    for name in names:
        src = json.loads((nd.DOCS / name / "source.json").read_text())
        area = box(*src["bounds_lonlat"])
        snaps = {k: json.loads((OUT / f"{name}_{k}.json").read_text()) for k in ("before", "after", "now")}
        polys = {k: {i: p for i, p in polygons(v).items() if p.intersects(area)} for k, v in snaps.items()}
        old = list(polys["before"].values())
        new_ids = set(polys["after"]) - set(polys["before"])
        new_2022 = [i for i in new_ids if not any(polys["after"][i].intersects(o) for o in old)]
        later = [i for i in set(polys["now"]) - set(polys["after"])
                 if not any(polys["now"][i].intersects(o) for o in old)]
        counts["areas"][name] = {
            "dates": {k: snaps[k].get("osm3s", {}).get("timestamp_osm_base") if k == "now" else
                      src["years"][k]["items"][0]["datetime"][:10] for k in snaps},
            "buildings_before_date": len(polys["before"]), "buildings_after_date": len(polys["after"]),
            "buildings_now": len(polys["now"]),
            "new_by_after_date_by_id": len(new_ids), "new_by_after_date_not_touching_2018": len(new_2022),
            "added_after_the_after_date_not_touching_2018": len(later),
        }
        print(name, counts["areas"][name], flush=True)
        # overlay on NAIP 2022: OSM at the 2022 date (cyan) and buildings added to OSM since (yellow)
        with rasterio.open(nd.RAW / name / "after.tif") as ds:
            crs, transform = ds.crs, ds.transform
            img = ds.read().transpose(1, 2, 0)
        panel = 768
        scale = panel / img.shape[1]
        im = Image.fromarray(img).resize((panel, panel), Image.LANCZOS)
        draw = ImageDraw.Draw(im)
        inv = ~transform
        for ids, colour in ((list(polys["after"]), (0, 255, 255)), (later, (255, 230, 0))):
            src_polys = polys["after"] if colour[0] == 0 else polys["now"]
            for i in ids:
                g = src_polys[i]
                for part in getattr(g, "geoms", [g]):
                    xs, ys = part.exterior.coords.xy
                    px, py = warp_points("EPSG:4326", crs, list(xs), list(ys))
                    pts = [tuple(c * scale for c in inv @ (x, y)) for x, y in zip(px, py, strict=True)]
                    draw.line(pts, fill=colour, width=2)
        c = counts["areas"][name]
        nd._label(im, f"cyan: in OSM on {c['dates']['after']} ({c['buildings_after_date']}); "
                      f"yellow: added later ({c['added_after_the_after_date_not_touching_2018']})")
        draw.text((6, panel - 18), "OSM (c) OpenStreetMap contributors, ODbL", fill=(255, 255, 255))
        im.save(DOCS / f"{name}.jpg", quality=85)
    (DOCS / "counts.json").write_text(json.dumps(counts, indent=2) + "\n")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["fetch", "render"])
    ap.add_argument("--areas", nargs="+", default=list(nd.AREAS))
    args = ap.parse_args()
    fetch(args.areas) if args.step == "fetch" else render(args.areas)


if __name__ == "__main__":
    main()

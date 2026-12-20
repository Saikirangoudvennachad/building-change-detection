"""Local server for the NAIP label tool (docs/naip-labels/protocol.md). No model output is used or shown.

    uv run python scripts/label_tool/serve.py          # then open http://127.0.0.1:8765/

Serves this folder (index.html, app.js, style.css, boxes/ from `scripts/naip_labels.py boxes`) on 127.0.0.1 only.
POST /save/<box_id> with {"points": [{"col": float, "row": float, "sure": bool}, ...]} (pixel positions in the
area's 2048 x 2048 grid) writes docs/naip-labels/raw/<box_id>.geojson: Points in EPSG:4326, converted with the
area's own CRS and transform from docs/naip-labels/boxes.json.
GET /saved/<box_id> returns that file, or 404.
"""

from __future__ import annotations

import argparse
import json
import time
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from rasterio.transform import Affine
from rasterio.warp import transform as warp_points

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BOXES = ROOT / "docs/naip-labels/boxes.json"
RAW = ROOT / "docs/naip-labels/raw"
MAX_BODY = 1_000_000


def _boxes() -> tuple[dict, dict]:
    d = json.loads(BOXES.read_text())
    return {b["id"]: b for b in d["boxes"]}, d["areas"]


def to_geojson(box: dict, area: dict, points: list[dict]) -> dict:
    c0, r0, w, h = box["window_px"]
    tr = Affine(*area["transform"])
    feats, xs, ys = [], [], []
    for p in points:
        col, row, sure = float(p["col"]), float(p["row"]), p["sure"]
        if not isinstance(sure, bool) or not (c0 <= col <= c0 + w and r0 <= row <= r0 + h):
            raise ValueError(f"bad point {p}")
        x, y = tr * (col, row)
        xs.append(x)
        ys.append(y)
        feats.append({"col": round(col, 2), "row": round(row, 2), "sure": sure})
    lons, lats = warp_points(area["crs"], "EPSG:4326", xs, ys) if xs else ([], [])
    return {"type": "FeatureCollection",
            "metadata": {"box_id": box["id"], "area": box["area"], "saved_utc": time.strftime(
                "%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "protocol": "docs/naip-labels/protocol.md",
                         "pixel_grid": "col/row in the area's 2048 x 2048 grid (exports/naip_labels/<area>)"},
            "features": [{"type": "Feature", "id": i,
                          "geometry": {"type": "Point", "coordinates": [round(lon, 8), round(lat, 8)]},
                          "properties": {"box_id": box["id"], **f}}
                         for i, (f, lon, lat) in enumerate(zip(feats, lons, lats, strict=True))]}


class Handler(SimpleHTTPRequestHandler):
    raw_dir = RAW

    def _json(self, code: int, obj: dict) -> None:
        body = json.dumps(obj).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def end_headers(self) -> None:
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self) -> None:
        if self.path.startswith("/saved/"):
            boxes, _ = _boxes()
            box_id = self.path.removeprefix("/saved/")
            f = self.raw_dir / f"{box_id}.geojson"
            if box_id not in boxes or not f.exists():
                return self._json(404, {"error": "not saved yet"})
            return self._json(200, json.loads(f.read_text()))
        return super().do_GET()

    def do_POST(self) -> None:
        if not self.path.startswith("/save/"):
            return self._json(404, {"error": "unknown path"})
        boxes, areas = _boxes()
        box_id = self.path.removeprefix("/save/")
        if box_id not in boxes:
            return self._json(400, {"error": f"unknown box {box_id!r}"})
        n = int(self.headers.get("Content-Length", 0))
        if not 0 < n <= MAX_BODY:
            return self._json(413, {"error": "body too large or empty"})
        try:
            points = json.loads(self.rfile.read(n))["points"]
            gj = to_geojson(boxes[box_id], areas[boxes[box_id]["area"]], points)
        except (ValueError, KeyError, TypeError) as e:
            return self._json(400, {"error": str(e)})
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        out = self.raw_dir / f"{box_id}.geojson"
        out.write_text(json.dumps(gj, indent=1) + "\n")
        n_sure = sum(f["properties"]["sure"] for f in gj["features"])
        shown = out.relative_to(ROOT) if out.is_relative_to(ROOT) else out
        print(f"saved {shown}: {n_sure} sure, {len(gj['features']) - n_sure} unsure", flush=True)
        return self._json(200, {"saved": str(shown), "sure": n_sure,
                                "unsure": len(gj["features"]) - n_sure})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--out", type=Path, default=RAW, help="where Save writes (default docs/naip-labels/raw)")
    args = ap.parse_args()
    Handler.raw_dir = args.out.resolve()
    if not (HERE / "boxes" / "boxes.json").exists():
        raise SystemExit("no box images: run `uv run python scripts/naip_labels.py boxes` (or tool-images) first")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), partial(Handler, directory=str(HERE)))
    print(f"label tool: http://127.0.0.1:{args.port}/  (Ctrl+C to stop)", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()

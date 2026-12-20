import importlib.util
import json
from pathlib import Path

import pytest
from rasterio.warp import transform as warp_points

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("label_serve", ROOT / "scripts/label_tool/serve.py")
serve = importlib.util.module_from_spec(spec)
spec.loader.exec_module(serve)


def test_to_geojson_matches_area_grid():
    d = json.loads((ROOT / "docs/naip-labels/boxes.json").read_text())
    b = d["boxes"][0]
    area = d["areas"][b["area"]]
    c0, r0, w, h = b["window_px"]
    gj = serve.to_geojson(b, area, [{"col": c0, "row": r0, "sure": True}, {"col": c0 + w, "row": r0 + h, "sure": False}])
    assert [f["properties"]["sure"] for f in gj["features"]] == [True, False]
    (x0, x1), (y0, y1) = warp_points("EPSG:4326", b["crs"], *zip(*[f["geometry"]["coordinates"] for f in gj["features"]]))
    minx, miny, maxx, maxy = b["bounds"]
    assert abs(x0 - minx) < 0.01 and abs(y0 - maxy) < 0.01   # top-left corner of the box
    assert abs(x1 - maxx) < 0.01 and abs(y1 - miny) < 0.01   # bottom-right corner
    with pytest.raises(ValueError):
        serve.to_geojson(b, area, [{"col": c0 - 1, "row": r0, "sure": True}])   # outside the box
    with pytest.raises(ValueError):
        serve.to_geojson(b, area, [{"col": c0, "row": r0, "sure": "yes"}])

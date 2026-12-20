"""GeoTIFF path (bcd.geo, bcd cli, service): synthetic GeoTIFF pairs with known transforms, no trained weights.

Position tolerance: output coordinates are rounded to 7 decimals (about 1 cm), so corners must match the
expected longitude/latitude within 1e-6 degree (about 0.1 m, a fifth of a pixel). Areas within 1%.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import rasterio
import torch
from fastapi.testclient import TestClient
from rasterio.transform import from_origin
from rasterio.warp import transform as warp_points
from shapely.geometry import shape

from bcd import geo
from bcd.cli import main as cli
from bcd.infer import Prediction, Predictor, binarize
from bcd.models import build_model
from bcd.onnx_export import export
from bcd.polygons import DEFAULT_CLEANUP
from bcd.service import Settings, create_app

DEG_TOL = 1e-6
UTM14 = "EPSG:32614"


class DiffPredictor:
    """Stub model: change wherever before and after differ (p = 0.9), elsewhere p = 0.1."""

    threshold = 0.5
    version = "diff-stub"

    def predict(self, a: np.ndarray, b: np.ndarray) -> Prediction:
        prob = np.where((a != b).any(axis=2), 0.9, 0.1).astype(np.float32)
        return Prediction(prob=prob, mask=binarize(prob, self.threshold))


def write_tif(path: Path, img: np.ndarray, crs: str | None, transform, **kw) -> Path:
    img = img if img.ndim == 3 else img[..., None]
    profile = {"driver": "GTiff", "height": img.shape[0], "width": img.shape[1], "count": img.shape[2],
               "dtype": img.dtype.name, "transform": transform, **({"crs": crs} if crs else {}), **kw}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(img.transpose(2, 0, 1))
    return path


def square_pair(tmp_path: Path, crs: str, transform, h: int, w: int, rows: slice, cols: slice):
    rng = np.random.default_rng(42)
    before = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    after = before.copy()
    after[rows, cols] = 255 - after[rows, cols]  # differs from before at every changed pixel
    return (write_tif(tmp_path / "before.tif", before, crs, transform),
            write_tif(tmp_path / "after.tif", after, crs, transform))


def run(a: Path, b: Path, predictor=None, block: int = 1024) -> geo.GeoResult:
    with rasterio.open(a) as ra, rasterio.open(b) as rb:
        return geo.detect(ra, rb, predictor or DiffPredictor(), DEFAULT_CLEANUP, block=block)


def exterior(feature: dict) -> np.ndarray:
    ring = np.array(feature["geometry"]["coordinates"][0])
    assert (ring[0] == ring[-1]).all()
    return ring[:-1]


def same_corners(got: np.ndarray, expected: list[tuple[float, float]], tol: float) -> bool:
    exp = np.array(expected)
    return len(got) == len(exp) and all(np.abs(exp - p).max(axis=1).min() <= tol for p in got)


def test_square_in_utm_lands_on_expected_lonlat(tmp_path: Path):
    # 600 x 700 px (not multiples of 256), 0.5 m pixels; square rows 200-300, cols 150-250 = 50 m x 50 m
    t = from_origin(620000.0, 3350000.0, 0.5, 0.5)
    a, b = square_pair(tmp_path, UTM14, t, 600, 700, slice(200, 300), slice(150, 250))
    res = run(a, b)
    gj = res.geojson
    assert len(gj["features"]) == 1 and not res.info.warnings
    f = gj["features"][0]
    # expected corners: pixel (col, row) -> UTM by the transform, by hand -> lon/lat with rasterio's PROJ
    xs = [620000 + 150 * 0.5, 620000 + 250 * 0.5]
    ys = [3350000 - 200 * 0.5, 3350000 - 300 * 0.5]
    lon, lat = warp_points(UTM14, "EPSG:4326", [xs[0], xs[1], xs[1], xs[0]], [ys[0], ys[0], ys[1], ys[1]])
    assert same_corners(exterior(f), list(zip(lon, lat, strict=True)), DEG_TOL)
    assert 26 < lat[0] < 32 and -102 < lon[0] < -96  # UTM 14N, Texas: x is longitude, y is latitude
    poly = shape(f["geometry"])
    assert poly.is_valid and poly.exterior.is_ccw  # RFC 7946 winding
    assert f["properties"]["area_m2"] == pytest.approx(2500.0, rel=0.01)
    assert f["properties"]["mean_confidence"] == pytest.approx(0.9, abs=1e-3)
    md = gj["metadata"]
    assert md["area_crs"] == UTM14 and md["pixel_size_m"] == [0.5, 0.5]


def test_square_in_wgs84_exact_corners_and_area(tmp_path: Path):
    # geographic source: corners are known by hand; area is measured in the UTM zone of the centre
    lon0, lat0, d = -97.75, 30.30, 5e-6
    t = from_origin(lon0, lat0, d, d)
    a, b = square_pair(tmp_path, "EPSG:4326", t, 300, 520, slice(50, 150), slice(100, 220))
    res = run(a, b)
    f = res.geojson["features"][0]
    lons, lats = [lon0 + 100 * d, lon0 + 220 * d], [lat0 - 50 * d, lat0 - 150 * d]
    corners = [(lons[0], lats[0]), (lons[1], lats[0]), (lons[1], lats[1]), (lons[0], lats[1])]
    assert same_corners(exterior(f), corners, 1e-7)
    assert res.geojson["metadata"]["area_crs"] == UTM14
    # expected area on the WGS 84 ellipsoid: meridional (M) and prime-vertical (N) radii at the centre latitude
    a_ax, e2 = 6378137.0, 0.00669437999014
    phi = math.radians((lats[0] + lats[1]) / 2)
    w = math.sqrt(1 - e2 * math.sin(phi) ** 2)
    m, n = a_ax * (1 - e2) / w**3, a_ax / w
    expected = (n * math.cos(phi) * math.radians(120 * d)) * (m * math.radians(100 * d))
    assert f["properties"]["area_m2"] == pytest.approx(expected, rel=0.01)


def test_pixel_size_warning_does_not_block(tmp_path: Path):
    a, b = square_pair(tmp_path, UTM14, from_origin(620000.0, 3350000.0, 1.0, 1.0), 512, 512,
                       slice(100, 200), slice(100, 200))
    res = run(a, b)
    assert len(res.info.warnings) == 1 and "1.00 m" in res.info.warnings[0]
    assert res.geojson["features"][0]["properties"]["area_m2"] == pytest.approx(10000.0, rel=0.01)


@pytest.mark.parametrize("case, reason", [
    ("crs", "crs_mismatch"),
    ("size", "size_mismatch"),
    ("transform", "transform_mismatch"),
    ("bands", "unsupported_bands"),
    ("dtype", "unsupported_dtype"),
    ("no_crs", "not_georeferenced"),
])
def test_pair_errors(tmp_path: Path, case: str, reason: str):
    t = from_origin(620000.0, 3350000.0, 0.5, 0.5)
    img = np.zeros((300, 400, 3), np.uint8)
    a = write_tif(tmp_path / "a.tif", img, UTM14, t)
    other = {"crs": ("EPSG:32615", t, img), "size": (UTM14, t, img[:, :384]),
             "transform": (UTM14, from_origin(620001.0, 3350000.0, 0.5, 0.5), img),
             "bands": (UTM14, t, np.zeros((300, 400, 4), np.uint8)),
             "dtype": (UTM14, t, img.astype(np.uint16)), "no_crs": (None, t, img)}[case]
    b = write_tif(tmp_path / "b.tif", other[2], other[0], other[1])
    with rasterio.open(a) as ra, rasterio.open(b) as rb, pytest.raises(geo.GeoInputError) as e:
        geo.check_pair(ra, rb)
    assert e.value.reason == reason and e.value.detail


def test_reflect_index_matches_numpy_pad():
    for n in (5, 100, 300):
        pad = min(n - 1, 255)
        j = np.arange(n + pad)
        assert (geo.reflect_index(j, n) == np.pad(np.arange(n), (0, pad), mode="reflect")).all()
    assert (geo.reflect_index(np.arange(4), 1) == 0).all()


def test_nodata_pixels_are_never_change(tmp_path: Path):
    t = from_origin(620000.0, 3350000.0, 0.5, 0.5)
    rng = np.random.default_rng(0)
    before = rng.integers(1, 256, (256, 256, 3), dtype=np.uint8)
    after = 255 - before  # every pixel differs
    after[:, :128] = 0  # left half nodata in "after"
    a = write_tif(tmp_path / "a.tif", before, UTM14, t)
    b = write_tif(tmp_path / "b.tif", after, UTM14, t, nodata=0)
    res = run(a, b)
    assert not res.mask[:, :128].any() and res.mask[:, 128:].all()


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("geo_model")
    torch.manual_seed(0)
    export(build_model("siamese_unet").eval(), d / "model.onnx")
    (d / "threshold.json").write_text(json.dumps({"threshold": 0.5}))
    rng = np.random.default_rng(1)
    x = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
    t = round(float(np.median(Predictor(d / "model.onnx").predict(x, 255 - x).prob)), 2)
    (d / "threshold.json").write_text(json.dumps({"threshold": t}))
    (d / "export.json").write_text(json.dumps({"model": "siamese_unet", "precision": "random-weights"}))
    return d


def test_padding_and_blocks_do_not_change_the_result(tmp_path: Path, model_dir: Path):
    # 300 x 520 px: padded to 512 x 768. Blocks of 256 must give exactly the whole-image result.
    a, b = square_pair(tmp_path, UTM14, from_origin(620000.0, 3350000.0, 0.5, 0.5), 300, 520,
                       slice(40, 200), slice(60, 300))
    p = Predictor(model_dir / "model.onnx")
    small, whole = run(a, b, p, block=256), run(a, b, p, block=1024)
    assert (small.mask == whole.mask).all() and (small.prob == whole.prob).all()
    with rasterio.open(a) as ra, rasterio.open(b) as rb:
        img_a, img_b = ra.read().transpose(1, 2, 0), rb.read().transpose(1, 2, 0)
    ri, ci = geo.reflect_index(np.arange(512), 300), geo.reflect_index(np.arange(768), 520)
    ref = p.predict(img_a[np.ix_(ri, ci)], img_b[np.ix_(ri, ci)])
    assert (whole.mask == ref.mask[:300, :520]).all()
    assert whole.mask.shape == (300, 520)


def test_cli_detect_writes_geojson_and_georeferenced_mask(tmp_path: Path, model_dir: Path, capsys):
    a, b = square_pair(tmp_path, UTM14, from_origin(620000.0, 3350000.0, 0.5, 0.5), 300, 520,
                       slice(40, 200), slice(60, 300))
    out, mask = tmp_path / "changes.geojson", tmp_path / "mask.tif"
    assert cli(["detect", str(a), str(b), "-o", str(out), "--model", str(model_dir / "model.onnx"),
                "--mask-out", str(mask)]) == 0
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    gj = json.loads(out.read_text())
    assert gj["type"] == "FeatureCollection" and summary["buildings"] == len(gj["features"])
    assert summary["peak_rss_mb"] > 0
    with rasterio.open(a) as src, rasterio.open(mask) as m:
        assert m.crs == src.crs and m.transform == src.transform and (m.width, m.height) == (520, 300)
        assert m.count == 1 and m.dtypes[0] == "uint8" and set(np.unique(m.read(1))) <= {0, 1}


def test_cli_errors(tmp_path: Path, model_dir: Path, capsys):
    t = from_origin(620000.0, 3350000.0, 0.5, 0.5)
    img = np.zeros((256, 256, 3), np.uint8)
    a = write_tif(tmp_path / "a.tif", img, UTM14, t)
    b = write_tif(tmp_path / "b.tif", img, "EPSG:32615", t)
    out = str(tmp_path / "o.geojson")
    assert cli(["detect", str(a), str(b), "-o", out, "--model", str(model_dir / "model.onnx")]) == 2
    assert "crs_mismatch" in capsys.readouterr().err
    assert cli(["detect", str(a), str(a), "-o", out, "--model", str(tmp_path / "none.onnx")]) == 2
    assert "No weights are shipped" in capsys.readouterr().err


def test_service_accepts_geotiff(tmp_path: Path, model_dir: Path):
    t = from_origin(620000.0, 3350000.0, 0.5, 0.5)
    a, b = square_pair(tmp_path, UTM14, t, 300, 520, slice(40, 200), slice(60, 300))
    files = {"before": ("a.tif", a.read_bytes(), "image/tiff"), "after": ("b.tif", b.read_bytes(), "image/tiff")}
    s = Settings(model=model_dir / "model.onnx", log_dir=tmp_path / "logs")
    with TestClient(create_app(s)) as c:
        r = c.post("/predict", files=files, data={"include_mask": "true"})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["image"] == {"width": 520, "height": 300, "format": "geotiff", "crs": UTM14}
        gj = body["geojson"]
        assert gj["metadata"]["coordinates"].startswith("EPSG:4326")
        # the image's four corners in lon/lat (the UTM grid is slightly rotated against lon/lat)
        lon, lat = warp_points(UTM14, "EPSG:4326", [620000, 620260, 620000, 620260],
                               [3350000, 3350000, 3349850, 3349850])
        for ft in gj["features"]:
            x, y = exterior(ft).T
            assert (x >= min(lon) - DEG_TOL).all() and (x <= max(lon) + DEG_TOL).all()
            assert (y >= min(lat) - DEG_TOL).all() and (y <= max(lat) + DEG_TOL).all()
            assert ft["properties"]["area_m2"] > 0
        assert body["summary"]["buildings"] == len(gj["features"]) and "mask_png_base64" in body

        bad = write_tif(tmp_path / "bad.tif", np.zeros((300, 520, 3), np.uint8), "EPSG:32615", t)
        r = c.post("/predict", files={**files, "after": ("bad.tif", bad.read_bytes(), "image/tiff")})
        assert r.status_code == 422 and r.json()["error"] == "crs_mismatch"
        r = c.post("/predict", files=files, data={"transform": "1,0,0,0,-1,0"})
        assert r.status_code == 422 and r.json()["error"] == "transform_with_geotiff"
        r = c.post("/predict", files={**files, "after": ("b.png", b"\x89PNG\r\n\x1a\n" + b"0" * 64, "image/png")})
        assert r.status_code == 422 and r.json()["error"] == "format_mismatch"
    logs = [json.loads(line) for f in (tmp_path / "logs").glob("*.jsonl") for line in f.read_text().splitlines()]
    assert len(logs) == 1 and logs[0]["format"] == "geotiff"


class RecordingPredictor(DiffPredictor):
    """Stub that records the blocks it is given."""

    def __init__(self):
        self.inputs = []

    def predict(self, a: np.ndarray, b: np.ndarray) -> Prediction:
        self.inputs.append((a.copy(), b.copy()))
        return super().predict(a, b)


def test_match_histogram_uses_whole_file_luts(tmp_path: Path):
    from bcd.histmatch import histmatch

    t = from_origin(620000.0, 3350000.0, 0.5, 0.5)
    rng = np.random.default_rng(3)
    before = rng.integers(120, 180, (512, 512, 3), dtype=np.uint8)  # bright, low contrast, like NAIP
    after = rng.integers(110, 200, (512, 512, 3), dtype=np.uint8)
    a, b = write_tif(tmp_path / "a.tif", before, UTM14, t), write_tif(tmp_path / "b.tif", after, UTM14, t)
    rec = RecordingPredictor()
    with rasterio.open(a) as ra, rasterio.open(b) as rb:
        geo.predict_windows(ra, rb, rec, block=256, match_histogram=True)
    blocks = [x[0] for x in rec.inputs]
    got_a = np.concatenate([np.concatenate(blocks[0:2], 1), np.concatenate(blocks[2:4], 1)], 0)
    assert (got_a == histmatch(before)).all()  # LUTs from the whole file, applied to every block
    with rasterio.open(a) as ra, rasterio.open(b) as rb:
        res = geo.detect(ra, rb, DiffPredictor(), DEFAULT_CLEANUP, match_histogram=True)
    assert res.geojson["metadata"]["match_histogram"] is True


def test_cli_and_service_match_histogram(tmp_path: Path, model_dir: Path, capsys):
    t = from_origin(620000.0, 3350000.0, 0.5, 0.5)
    a, b = square_pair(tmp_path, UTM14, t, 256, 256, slice(40, 200), slice(60, 200))
    out = str(tmp_path / "o.geojson")
    assert cli(["detect", str(a), str(b), "-o", out, "--model", str(model_dir / "model.onnx"), "--match-histogram"]) == 0
    assert json.loads(capsys.readouterr().out.strip().splitlines()[-1])["match_histogram"] is True
    files = {"before": ("a.tif", a.read_bytes(), "image/tiff"), "after": ("b.tif", b.read_bytes(), "image/tiff")}
    s = Settings(model=model_dir / "model.onnx", log_dir=tmp_path / "logs")
    with TestClient(create_app(s)) as c:
        r = c.post("/predict", files=files, data={"match_histogram": "true"})
        assert r.status_code == 200 and r.json()["model"]["match_histogram"] is True
        r = c.post("/predict", files=files)
        assert r.status_code == 200 and r.json()["model"]["match_histogram"] is False

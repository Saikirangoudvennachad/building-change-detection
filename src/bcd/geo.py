"""GeoTIFF pairs in, building-change polygons in EPSG:4326 out (rasterio + the torch-free Predictor).

Steps:
  1. check_pair: both files are 3-band (RGB) uint8 with a CRS, and share the same CRS, size and pixel grid
     (all four corners within 1/1000 pixel). Anything else is an error: nothing is reprojected silently.
  2. predict_windows: the image is read in square blocks (default 1024 px, 16 tiles of 256 px), so the
     input pixels and the model's tensors in memory do not grow with the image. Sides that are not
     multiples of 256 are padded by reflection to the next multiple and cropped back after inference. The
     padding is defined on the whole image, so the result does not depend on the block size.
     The full-size change mask (1 byte/pixel) and probability (float16, 2 bytes/pixel) are kept in memory,
     because polygons are traced across block borders.
  3. polygons: the same cleanup and tracing as the PNG path (bcd.polygons, parameters selected on LEVIR-CD
     val, in pixels), then pixel -> source CRS with the file's affine transform -> EPSG:4326 (RFC 7946:
     longitude/latitude, exterior rings counter-clockwise).
  4. areas in m2 are measured in a projected CRS: the source CRS if it is projected (and not Mercator,
     whose scale changes with latitude), otherwise the UTM zone of the image centre (WGS 84).

The model was trained on LEVIR-CD at 0.5 m per pixel; images whose pixel size is far from that get a
warning (not an error).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import rasterio
import shapely
from rasterio.crs import CRS
from rasterio.enums import MaskFlags
from rasterio.io import DatasetReader
from rasterio.warp import transform as warp_points
from rasterio.warp import transform_geom
from rasterio.windows import Window
from shapely.geometry import mapping, shape
from shapely.geometry.polygon import orient

from bcd import histmatch
from bcd.infer import TILE
from bcd.polygons import LEVIR_PIXEL_M, CleanupParams, PolygonStats, _affine, mask_to_polygons, n_vertices

WGS84 = CRS.from_epsg(4326)
PIXEL_WARN_RATIO = 1.25  # warn when the pixel size is outside [0.5 / 1.25, 0.5 * 1.25] = [0.4, 0.625] m
GRID_TOLERANCE_PX = 1e-3  # grids match when every corner of one is within this many pixels of the other's
COORD_DECIMALS = 7  # output longitude/latitude decimals (1e-7 degree is about 1 cm)


class GeoInputError(ValueError):
    """An input pair that cannot be processed; reason is a short machine-readable code."""

    def __init__(self, reason: str, detail: str):
        super().__init__(detail)
        self.reason = reason
        self.detail = detail


@dataclass
class GeoInfo:
    crs: CRS
    transform: rasterio.Affine
    width: int
    height: int
    area_crs: CRS
    pixel_size_m: tuple[float, float]  # ground size of one pixel (x, y) at the image centre
    centre_lonlat: tuple[float, float]
    warnings: list[str] = field(default_factory=list)


def _check_one(ds: DatasetReader, name: str) -> None:
    if ds.count != 3:
        raise GeoInputError("unsupported_bands",
                            f"{name}: {ds.count} band(s); expected 3 (RGB). For 4-band imagery such as NAIP "
                            "(R, G, B, NIR), write an RGB copy with bands 1-3 first.")
    if set(ds.dtypes) != {"uint8"}:
        raise GeoInputError("unsupported_dtype",
                            f"{name}: data type {ds.dtypes[0]}; expected uint8 (0-255 per channel). Rescale "
                            "to 8 bits first; the model was trained on 8-bit RGB.")
    if ds.crs is None:
        raise GeoInputError("not_georeferenced", f"{name}: no coordinate reference system")
    if ds.transform.is_identity or ds.transform.determinant == 0:
        raise GeoInputError("not_georeferenced", f"{name}: no valid geotransform")


def _corners(w: int, h: int) -> list[tuple[int, int]]:
    return [(0, 0), (w, 0), (0, h), (w, h)]


def _is_mercator(crs: CRS) -> bool:
    return crs.to_dict().get("proj") == "merc" or crs.to_epsg() in (3857, 3395, 900913)


def utm_crs(lon: float, lat: float) -> CRS:
    """WGS 84 / UTM zone containing (lon, lat)."""
    zone = min(max(int((lon + 180.0) // 6.0) + 1, 1), 60)
    return CRS.from_epsg((32600 if lat >= 0 else 32700) + zone)


def _linear_factor(crs: CRS) -> float:
    """Metres per unit of a projected CRS (1.0 for metres, 0.3048 for feet, ...)."""
    return float(crs.linear_units_factor[1])


def check_pair(a: DatasetReader, b: DatasetReader) -> GeoInfo:
    """Validate a before/after pair (see module docstring) and describe its grid."""
    _check_one(a, "before")
    _check_one(b, "after")
    if a.crs != b.crs:
        raise GeoInputError("crs_mismatch", f"before is in {a.crs.to_string()}, after is in {b.crs.to_string()}; "
                                            "reproject one onto the other's grid first")
    if (a.width, a.height) != (b.width, b.height):
        raise GeoInputError("size_mismatch",
                            f"before is {a.width}x{a.height}, after is {b.width}x{b.height} pixels; both "
                            "must cover the same pixel grid")
    to_a_px = ~a.transform @ b.transform  # pixel of b -> pixel of a
    off = max(math.dist(to_a_px @ c, c) for c in _corners(a.width, a.height))
    if off > GRID_TOLERANCE_PX:
        raise GeoInputError("transform_mismatch",
                            f"the two pixel grids differ by up to {off:.3g} pixels (same CRS and size, different "
                            "geotransform); resample both onto one grid first")

    w, h = a.width, a.height
    cx, cy = a.transform @ (w / 2, h / 2)
    lon, lat = (v[0] for v in warp_points(a.crs, WGS84, [cx], [cy]))
    area_crs = a.crs if a.crs.is_projected and not _is_mercator(a.crs) else utm_crs(lon, lat)
    # ground size of the centre pixel: its +1 column and +1 row neighbours, measured in the area CRS
    pts = [a.transform @ (w / 2 + dx, h / 2 + dy) for dx, dy in ((0, 0), (1, 0), (0, 1))]
    xs, ys = warp_points(a.crs, area_crs, [p[0] for p in pts], [p[1] for p in pts])
    f = _linear_factor(area_crs)
    px = (math.dist((xs[0], ys[0]), (xs[1], ys[1])) * f, math.dist((xs[0], ys[0]), (xs[2], ys[2])) * f)
    info = GeoInfo(a.crs, a.transform, w, h, area_crs, px, (lon, lat))
    mean_px = (px[0] + px[1]) / 2
    if not LEVIR_PIXEL_M / PIXEL_WARN_RATIO <= mean_px <= LEVIR_PIXEL_M * PIXEL_WARN_RATIO:
        info.warnings.append(
            f"pixel size is {mean_px:.2f} m; the model was trained at {LEVIR_PIXEL_M} m per pixel (LEVIR-CD), so "
            f"results may be worse. Consider resampling to {LEVIR_PIXEL_M} m.")
    return info


def reflect_index(j: np.ndarray, n: int) -> np.ndarray:
    """Index into [0, n) of position j of the image extended by mirror reflection (edge pixel not repeated)."""
    if n == 1:
        return np.zeros_like(j)
    period = 2 * n - 2
    m = np.mod(j, period)
    return np.where(m < n, m, period - m)


def _read_block(ds: DatasetReader, rows: np.ndarray, cols: np.ndarray, masks: bool = False) -> np.ndarray:
    """Pixels at (rows x cols) of the reflection-extended image -> HWC uint8 (or HW validity mask)."""
    r0, r1, c0, c1 = int(rows.min()), int(rows.max()) + 1, int(cols.min()), int(cols.max()) + 1
    win = Window(c0, r0, c1 - c0, r1 - r0)
    if masks:
        return ds.dataset_mask(window=win)[np.ix_(rows - r0, cols - c0)] > 0
    data = ds.read(window=win)
    return data[:, rows - r0][:, :, cols - c0].transpose(1, 2, 0)


def _all_valid(ds: DatasetReader) -> bool:
    return all(MaskFlags.all_valid in flags for flags in ds.mask_flag_enums)


def file_histogram(ds: DatasetReader, block: int = 1024) -> np.ndarray:
    """[3, 256] counts of bands 1-3 over the whole file (valid pixels only), read block by block."""
    hist = np.zeros((3, 256), np.int64)
    all_valid = _all_valid(ds)
    for r0 in range(0, ds.height, block):
        for c0 in range(0, ds.width, block):
            win = Window(c0, r0, min(block, ds.width - c0), min(block, ds.height - r0))
            img = ds.read(window=win).transpose(1, 2, 0)
            hist += histmatch.histogram(img, None if all_valid else ds.dataset_mask(window=win) > 0)
    return hist


def predict_windows(a: DatasetReader, b: DatasetReader, predictor, block: int = 1024,
                    match_histogram: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Change mask (bool [H, W]) and probability (float16 [H, W]) of a checked pair, block by block.
    Pixels that are nodata in either file are never marked as change. With match_histogram, each file is first
    matched to the LEVIR-CD train reference (bcd.histmatch), using lookup tables from its whole-file histogram."""
    if block % TILE:
        raise ValueError(f"block must be a multiple of {TILE}")
    h, w = a.height, a.width
    hp, wp = -(-h // TILE) * TILE, -(-w // TILE) * TILE
    mask = np.zeros((h, w), dtype=bool)
    prob = np.zeros((h, w), dtype=np.float16)
    check_valid = not (_all_valid(a) and _all_valid(b))
    tables = None
    if match_histogram:
        ref = histmatch.reference()
        tables = [histmatch.luts(file_histogram(ds, block), ref) for ds in (a, b)]

    def read(ds, k, rows, cols):
        img = _read_block(ds, rows, cols)
        return img if tables is None else histmatch.apply(img, tables[k])

    for r0 in range(0, hp, block):
        rows = reflect_index(np.arange(r0, min(r0 + block, hp)), h)
        for c0 in range(0, wp, block):
            cols = reflect_index(np.arange(c0, min(c0 + block, wp)), w)
            pred = predictor.predict(read(a, 0, rows, cols), read(b, 1, rows, cols))
            nr, nc = min(r0 + block, h) - r0, min(c0 + block, w) - c0
            if nr <= 0 or nc <= 0:
                continue
            m = pred.mask[:nr, :nc]
            if check_valid:
                real_r, real_c = rows[:nr], cols[:nc]
                m = m & _read_block(a, real_r, real_c, masks=True) & _read_block(b, real_r, real_c, masks=True)
            mask[r0:r0 + nr, c0:c0 + nc] = m
            prob[r0:r0 + nr, c0:c0 + nc] = pred.prob[:nr, :nc]
    return mask, prob


def mean_inside(poly, prob: np.ndarray) -> float | None:
    """Mean probability of the pixels whose centre lies inside poly (pixel coordinates)."""
    x0, y0, x1, y1 = poly.bounds
    h, w = prob.shape
    c0, c1 = max(int(np.floor(x0)), 0), min(int(np.ceil(x1)), w)
    r0, r1 = max(int(np.floor(y0)), 0), min(int(np.ceil(y1)), h)
    if c1 <= c0 or r1 <= r0:
        return None
    xs, ys = np.meshgrid(np.arange(c0, c1) + 0.5, np.arange(r0, r1) + 0.5)
    inside = shapely.contains_xy(poly, xs, ys)
    return float(prob[r0:r1, c0:c1][inside].astype(np.float32).mean()) if inside.any() else None


def _round(geom, decimals: int = COORD_DECIMALS):
    return shapely.transform(geom, lambda c: np.round(c, decimals))


def to_wgs84_features(polys: list, prob: np.ndarray, info: GeoInfo) -> list[dict]:
    """GeoJSON features in EPSG:4326 with area_m2 (in info.area_crs) and mean_confidence."""
    t = tuple(info.transform)[:6]
    same = info.area_crs == info.crs
    f = _linear_factor(info.area_crs)
    features = []
    for i, poly in enumerate(polys):
        g_src = _affine(poly, t)
        g_area = g_src if same else shape(transform_geom(info.crs, info.area_crs, mapping(g_src)))
        g_ll = orient(_round(shape(transform_geom(info.crs, WGS84, mapping(g_src)))), sign=1.0)
        conf = mean_inside(poly, prob)
        features.append({
            "type": "Feature", "id": i, "geometry": mapping(g_ll),
            "properties": {"id": i, "area_m2": round(g_area.area * f * f, 1),
                           "mean_confidence": None if conf is None else round(conf, 3),
                           "vertices": n_vertices(poly)},
        })
    return features


@dataclass
class GeoResult:
    info: GeoInfo
    mask: np.ndarray
    prob: np.ndarray
    polygons: list
    stats: PolygonStats
    geojson: dict


def detect(a: DatasetReader, b: DatasetReader, predictor, cleanup: CleanupParams, block: int = 1024,
           match_histogram: bool = False) -> GeoResult:
    """Full GeoTIFF path: check, predict block by block, polygons, EPSG:4326 GeoJSON."""
    info = check_pair(a, b)
    mask, prob = predict_windows(a, b, predictor, block, match_histogram)
    polys, stats = mask_to_polygons(mask, cleanup)
    features = to_wgs84_features(polys, prob, info)
    gj = {
        "type": "FeatureCollection",
        "features": features,
        # foreign member (RFC 7946 section 6.1): how the file was made; viewers ignore it
        "metadata": {
            "coordinates": "EPSG:4326 longitude, latitude (RFC 7946)",
            "source_crs": info.crs.to_string(), "area_crs": info.area_crs.to_string(),
            "width": info.width, "height": info.height,
            "pixel_size_m": [round(v, 4) for v in info.pixel_size_m],
            "model_version": getattr(predictor, "version", None), "threshold": predictor.threshold,
            "cleanup_px": cleanup.__dict__, "buildings": len(features),
            "total_area_m2": round(sum(ft["properties"]["area_m2"] for ft in features), 1),
            "match_histogram": match_histogram,
            "warnings": info.warnings,
        },
    }
    return GeoResult(info, mask, prob, polys, stats, gj)


def write_mask(path, mask: np.ndarray, info: GeoInfo) -> None:
    """Change mask as a 1-band uint8 GeoTIFF (1 = change, 0 = no change) on the source grid."""
    profile = {"driver": "GTiff", "width": info.width, "height": info.height, "count": 1, "dtype": "uint8",
               "crs": info.crs, "transform": info.transform, "compress": "deflate", "tiled": True,
               "blockxsize": TILE, "blockysize": TILE}
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(mask.astype(np.uint8), 1)

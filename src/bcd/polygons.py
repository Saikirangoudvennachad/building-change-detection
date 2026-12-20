"""Change mask -> one clean polygon per building -> GeoJSON. numpy + OpenCV + Shapely (no torch).

Pipeline (ideas adapted from the author's earlier aerial-polygon-cleanup project, written fresh here):
  1. clean_mask: morphological closing with an elliptical kernel (bridges thin gaps), removal of connected
     components below min_area_px (speckles), filling of holes below max_hole_px.
  2. trace: each 4-connected component becomes the exact union of its pixel squares, so outlines follow
     pixel edges, holes included, and the traced polygon covers exactly the component's pixels.
  3. simplify: Douglas-Peucker with preserve_topology=True at simplify_px (pixels).
  4. validate / repair: shapely.is_valid, then shapely.make_valid for any invalid polygon; polygonal parts
     below min_area_px are dropped.

Coordinates: pixel space with the origin at the top-left corner of the image, x = column, y = row, a pixel
(r, c) covering [c, c+1] x [r, r+1]. An optional affine transform (a, b, c, d, e, f) maps them to
x' = a*x + b*y + c, y' = d*x + e*y + f (the GDAL/rasterio convention).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np
import shapely
from shapely.geometry import Polygon, mapping
from shapely.geometry.base import BaseGeometry

# LEVIR-CD ground sampling distance: 0.5 m per pixel (Chen & Shi, Remote Sensing 12(10):1662, 2020).
LEVIR_PIXEL_M = 0.5


@dataclass(frozen=True)
class CleanupParams:
    close_px: int = 0  # diameter of the elliptical closing kernel; 0 or 1 = no closing
    min_area_px: int = 0  # components (and final polygons) smaller than this are dropped
    max_hole_px: int = 0  # holes smaller than this are filled; 0 = keep all holes
    simplify_px: float = 0.0  # Douglas-Peucker tolerance in pixels; 0 = only collinear points removed


# Selected on LEVIR-CD val with the U-Net INT8 static model (scripts/polygon_eval.py tune); in pixels at 0.5 m.
DEFAULT_CLEANUP = CleanupParams(close_px=0, min_area_px=256, max_hole_px=32, simplify_px=1.5)


@dataclass
class PolygonStats:
    traced: int = 0  # polygons traced from the cleaned mask
    invalid_before_repair: int = 0  # after simplification, before make_valid
    invalid_after_repair: int = 0
    vertices_before: list[int] = field(default_factory=list)  # per traced polygon, collinear points removed
    vertices_after: list[int] = field(default_factory=list)  # per final polygon

    def as_dict(self) -> dict:
        return asdict(self)


def clean_mask(mask: np.ndarray, p: CleanupParams) -> np.ndarray:
    """bool [H, W] -> cleaned bool [H, W]."""
    m = mask.astype(np.uint8)
    if p.close_px > 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (p.close_px, p.close_px))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, k)  # OpenCV's default border never erodes at the edge
    if p.min_area_px > 0:
        _, lab, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=4)
        keep = stats[:, cv2.CC_STAT_AREA] >= p.min_area_px
        keep[0] = False
        m = keep[lab].astype(np.uint8)
    if p.max_hole_px > 0:
        # background is 8-connected (dual of 4-connected foreground); a hole does not touch the border
        _, lab, stats, _ = cv2.connectedComponentsWithStats((m == 0).astype(np.uint8), connectivity=8)
        h, w = m.shape
        x, y = stats[:, cv2.CC_STAT_LEFT], stats[:, cv2.CC_STAT_TOP]
        bw, bh = stats[:, cv2.CC_STAT_WIDTH], stats[:, cv2.CC_STAT_HEIGHT]
        inner = (x > 0) & (y > 0) & (x + bw < w) & (y + bh < h)
        fill = inner & (stats[:, cv2.CC_STAT_AREA] < p.max_hole_px)
        fill[0] = False
        m = np.where(fill[lab], 1, m).astype(np.uint8)
    return m.astype(bool)


def components(mask: np.ndarray) -> tuple[int, np.ndarray]:
    """4-connected components: (count, labels [H, W] int32 with 0 = background)."""
    n, lab = cv2.connectedComponents(mask.astype(np.uint8), connectivity=4)
    return n - 1, lab


def _component_polygon(region: np.ndarray, y0: int, x0: int) -> BaseGeometry:
    """Exact union of the pixel squares of a bool crop whose top-left pixel is (y0, x0)."""
    padded = np.pad(region.astype(np.int8), ((0, 0), (1, 1)))
    d = np.diff(padded, axis=1)
    rows_s, cols_s = np.nonzero(d == 1)
    _, cols_e = np.nonzero(d == -1)  # same row order as starts
    boxes = shapely.box(x0 + cols_s, y0 + rows_s, x0 + cols_e, y0 + rows_s + 1)
    return shapely.union_all(boxes)


def _polygons(geom: BaseGeometry) -> list[Polygon]:
    if geom.is_empty:
        return []
    if isinstance(geom, Polygon):
        return [geom]
    return [g for part in getattr(geom, "geoms", []) for g in _polygons(part)]


def n_vertices(poly: Polygon) -> int:
    """Distinct vertices over the exterior and interior rings (closing point not counted)."""
    return sum(len(r.coords) - 1 for r in [poly.exterior, *poly.interiors])


def trace(mask: np.ndarray) -> list[Polygon]:
    """One polygon per 4-connected component, following pixel edges, collinear points removed."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats(mask.astype(np.uint8), connectivity=4)
    out = []
    for i in range(1, n):
        x, y, w, h = (int(v) for v in stats[i, :4])
        geom = _component_polygon(lab[y:y + h, x:x + w] == i, y, x)
        out.extend(shapely.simplify(g, 0.0) for g in _polygons(geom))
    return out


def mask_to_polygons(mask: np.ndarray, p: CleanupParams) -> tuple[list[Polygon], PolygonStats]:
    """Cleaned, simplified, valid polygons (pixel coordinates) and the statistics of the run."""
    stats = PolygonStats()
    traced = trace(clean_mask(mask, p))
    stats.traced = len(traced)
    stats.vertices_before = [n_vertices(t) for t in traced]
    final: list[Polygon] = []
    for t in traced:
        s = shapely.simplify(t, p.simplify_px, preserve_topology=True) if p.simplify_px > 0 else t
        if not s.is_valid:
            stats.invalid_before_repair += 1
            s = shapely.make_valid(s)
        for part in _polygons(s):
            if not part.is_valid:
                stats.invalid_after_repair += 1
            if part.area >= max(p.min_area_px, 1e-9):
                final.append(part)
    stats.vertices_after = [n_vertices(f) for f in final]
    return final, stats


def rasterize(polys: list[Polygon], shape: tuple[int, int], labels: bool = False) -> np.ndarray:
    """Pixels whose centre lies inside a polygon. labels=True: int32 image, polygon i -> i + 1."""
    out = np.zeros(shape, dtype=np.int32 if labels else bool)
    h, w = shape
    for i, poly in enumerate(polys, start=1):
        x0, y0, x1, y1 = poly.bounds
        c0, c1 = max(int(np.floor(x0)), 0), min(int(np.ceil(x1)), w)
        r0, r1 = max(int(np.floor(y0)), 0), min(int(np.ceil(y1)), h)
        if c1 <= c0 or r1 <= r0:
            continue
        xs, ys = np.meshgrid(np.arange(c0, c1) + 0.5, np.arange(r0, r1) + 0.5)
        inside = shapely.contains_xy(poly, xs, ys)
        if labels:
            out[r0:r1, c0:c1][inside] = i
        else:
            out[r0:r1, c0:c1] |= inside
    return out


def match_buildings(pred: np.ndarray, gt: np.ndarray, iou: float = 0.5) -> dict:
    """One-to-one matching of instance label images (0 = background) at IoU >= iou, greedy by IoU."""
    n_pred, n_gt = int(pred.max()), int(gt.max())
    area_p = np.bincount(pred.ravel(), minlength=n_pred + 1)
    area_g = np.bincount(gt.ravel(), minlength=n_gt + 1)
    both = (pred > 0) & (gt > 0)
    pairs, inter = np.unique(pred[both].astype(np.int64) * (n_gt + 1) + gt[both], return_counts=True)
    pi, gi = pairs // (n_gt + 1), pairs % (n_gt + 1)
    ious = inter / (area_p[pi] + area_g[gi] - inter)
    used_p, used_g, tp = set(), set(), 0
    for k in np.argsort(-ious, kind="stable"):
        if ious[k] < iou:
            break
        if pi[k] not in used_p and gi[k] not in used_g:
            used_p.add(pi[k])
            used_g.add(gi[k])
            tp += 1
    return {"tp": tp, "fp": n_pred - tp, "fn": n_gt - tp}


def _affine(geom: BaseGeometry, t: tuple[float, ...] | None) -> BaseGeometry:
    if t is None:
        return geom
    a, b, c, d, e, f = t
    return shapely.affinity.affine_transform(geom, [a, b, d, e, c, f])


def to_geojson(polys: list[Polygon], transform: tuple[float, ...] | None = None,
               pixel_size_m: float | None = LEVIR_PIXEL_M) -> dict:
    """GeoJSON FeatureCollection. Without transform, coordinates are pixels (x = column, y = row, y down).
    Rings are wound per RFC 7946 (exterior counter-clockwise) in the output coordinate space."""
    features = []
    for i, poly in enumerate(polys):
        g = shapely.geometry.polygon.orient(_affine(poly, transform), sign=1.0)
        props = {"id": i, "area_px": round(poly.area, 2), "vertices": n_vertices(poly)}
        if pixel_size_m:
            props["area_m2"] = round(poly.area * pixel_size_m**2, 2)
        features.append({"type": "Feature", "id": i, "geometry": mapping(g), "properties": props})
    return {
        "type": "FeatureCollection",
        "coordinate_system": "affine" if transform else "pixel",
        **({"transform": list(transform)} if transform else {}),
        "features": features,
    }

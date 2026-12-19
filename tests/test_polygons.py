"""Mask -> polygon cleanup on synthetic masks with known shapes."""

from __future__ import annotations

import json

import numpy as np
import pytest
import shapely
from shapely.geometry import shape

from bcd.polygons import (
    LEVIR_PIXEL_M,
    CleanupParams,
    clean_mask,
    mask_to_polygons,
    match_buildings,
    rasterize,
    to_geojson,
    trace,
)


def blank(h: int = 64, w: int = 64) -> np.ndarray:
    return np.zeros((h, w), dtype=bool)


def test_rectangle_is_exact_four_vertex_polygon():
    m = blank()
    m[10:20, 5:35] = True
    (poly,), st = mask_to_polygons(m, CleanupParams())
    assert poly.area == 300 and poly.bounds == (5, 10, 35, 20)
    assert st.vertices_after == [4]


def test_l_shape_has_six_vertices():
    m = blank()
    m[10:30, 10:20] = True
    m[20:30, 20:40] = True
    (poly,), _ = mask_to_polygons(m, CleanupParams())
    assert poly.area == 200 + 200 and len(poly.exterior.coords) - 1 == 6


def test_hole_is_kept_or_filled_by_size():
    m = blank()
    m[10:40, 10:40] = True
    m[20:24, 20:24] = False  # 16 px hole
    (poly,), _ = mask_to_polygons(m, CleanupParams())
    assert len(poly.interiors) == 1 and poly.area == 900 - 16
    (filled,), _ = mask_to_polygons(m, CleanupParams(max_hole_px=17))
    assert len(filled.interiors) == 0 and filled.area == 900
    (kept,), _ = mask_to_polygons(m, CleanupParams(max_hole_px=16))  # strictly smaller than the limit
    assert len(kept.interiors) == 1


def test_background_touching_border_is_not_a_hole():
    m = blank()
    m[:, 10:20] = True
    m[:, 30:40] = True  # the strip between them touches the border: not a hole
    assert clean_mask(m, CleanupParams(max_hole_px=10_000)).sum() == m.sum()


def test_touching_buildings_four_vs_diagonal_connectivity():
    m = blank()
    m[10:20, 10:20] = True
    m[10:20, 20:30] = True  # shares an edge: one building
    assert len(trace(m)) == 1
    d = blank()
    d[10:20, 10:20] = True
    d[20:30, 20:30] = True  # touches only at a corner: two buildings (4-connectivity)
    polys = trace(d)
    assert len(polys) == 2 and all(p.is_valid for p in polys)


def test_speckles_dropped_and_gap_closed():
    m = blank()
    m[10:30, 10:20] = True
    m[10:30, 21:31] = True  # 1-px gap
    m[50, 50] = True  # speckle
    polys, _ = mask_to_polygons(m, CleanupParams(close_px=3, min_area_px=5))
    assert len(polys) == 1 and polys[0].area >= 400


def test_simplify_reduces_staircase_and_repair_leaves_no_invalid():
    yy, xx = np.mgrid[:128, :128]
    m = (xx - 64) ** 2 / 50**2 + (yy - 64) ** 2 / 30**2 <= 1  # ellipse: staircase outline
    m[60:68, 60:68] = False
    _, raw = mask_to_polygons(m, CleanupParams())
    polys, st = mask_to_polygons(m, CleanupParams(simplify_px=1.5))
    assert st.vertices_after[0] < raw.vertices_before[0] / 3
    assert st.invalid_after_repair == 0 and all(p.is_valid for p in polys)
    assert abs(polys[0].area - m.sum()) / m.sum() < 0.02


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_trace_then_rasterize_is_exact_on_random_masks(seed: int):
    rng = np.random.default_rng(seed)
    m = rng.random((48, 48)) < 0.45  # many holes, pinches and diagonal contacts
    polys = trace(m)
    assert all(p.is_valid for p in polys)
    assert (rasterize(polys, m.shape) == m).all()


def test_invalid_simplification_is_repaired():
    rng = np.random.default_rng(3)
    m = rng.random((64, 64)) < 0.6
    polys, st = mask_to_polygons(m, CleanupParams(simplify_px=3.0))
    assert st.invalid_after_repair == 0 and all(p.is_valid for p in polys)


def test_match_buildings_iou_half():
    gt = np.zeros((20, 40), np.int32)
    gt[0:10, 0:10] = 1
    gt[0:10, 20:30] = 2
    pred = np.zeros_like(gt)
    pred[0:10, 0:8] = 1  # IoU 0.8 with gt 1
    pred[0:10, 26:36] = 2  # IoU 4/16 = 0.25 with gt 2
    pred[15:20, 0:5] = 3  # no overlap
    assert match_buildings(pred, gt) == {"tp": 1, "fp": 2, "fn": 1}


def test_geojson_pixel_and_affine_coordinates():
    m = blank()
    m[10:20, 5:35] = True
    polys, _ = mask_to_polygons(m, CleanupParams())
    gj = json.loads(json.dumps(to_geojson(polys)))
    assert gj["coordinate_system"] == "pixel"
    f = gj["features"][0]
    assert f["properties"]["area_m2"] == 300 * LEVIR_PIXEL_M**2
    g = shape(f["geometry"])
    assert g.bounds == (5, 10, 35, 20) and g.exterior.is_ccw
    # 0.5 m pixels, north-up: x' = 500000 + 0.5 x, y' = 4000000 - 0.5 y
    t = (0.5, 0.0, 500000.0, 0.0, -0.5, 4000000.0)
    ga = shape(to_geojson(polys, transform=t)["features"][0]["geometry"])
    assert ga.bounds == (500002.5, 3999990.0, 500017.5, 3999995.0)
    assert ga.exterior.is_ccw and shapely.area(ga) == 300 * 0.25

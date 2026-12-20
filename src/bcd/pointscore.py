"""Score predicted polygons against hand-labelled points (docs/naip-labels/protocol.md).

Everything is in one projected CRS (metres). For one box:

- labels: points, each sure or unsure. Only points inside the box are used.
- predictions: polygons from the whole area. A polygon is "in the box" if its centroid is inside the box.
- a sure point is found if it lies inside (or on the edge of) any predicted polygon, in the box or not;
- an in-box polygon is correct if it contains at least one sure point;
- an in-box polygon that contains no sure point but at least one unsure point is left out of precision;
- recall = found / sure points; precision = correct / (in-box polygons - unsure-only polygons);
- houses per correct polygon = sure points inside correct polygons / correct polygons.

Pooled numbers sum the counts over boxes before dividing (micro average).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

from shapely.geometry import Point, Polygon, box


@dataclass
class Counts:
    sure_points: int = 0
    unsure_points: int = 0
    found: int = 0
    polygons_in_box: int = 0
    unsure_only: int = 0
    correct: int = 0
    points_in_correct: int = 0

    def __add__(self, o: Counts) -> Counts:
        return Counts(**{k: v + getattr(o, k) for k, v in asdict(self).items()})

    def metrics(self) -> dict:
        def ratio(a: int, b: int) -> float | None:
            return None if b == 0 else a / b

        r = ratio(self.found, self.sure_points)
        p = ratio(self.correct, self.polygons_in_box - self.unsure_only)
        f1 = None if r is None or p is None or r + p == 0 else 2 * p * r / (p + r)
        return {**asdict(self), "recall": r, "precision": p, "f1": f1,
                "houses_per_correct_polygon": ratio(self.points_in_correct, self.correct)}


def score_box(bounds: tuple[float, float, float, float], points: list[tuple[float, float, bool]],
              polygons: list[Polygon]) -> Counts:
    """bounds = (minx, miny, maxx, maxy); points = (x, y, sure)."""
    b = box(*bounds)
    pts = [(Point(x, y), sure) for x, y, sure in points if b.covers(Point(x, y))]
    sure = [p for p, s in pts if s]
    unsure = [p for p, s in pts if not s]
    c = Counts(sure_points=len(sure), unsure_points=len(unsure))
    c.found = sum(1 for p in sure if any(g.covers(p) for g in polygons))
    for g in polygons:
        if not b.covers(g.centroid):
            continue
        c.polygons_in_box += 1
        n_sure = sum(1 for p in sure if g.covers(p))
        if n_sure:
            c.correct += 1
            c.points_in_correct += n_sure
        elif any(g.covers(p) for p in unsure):
            c.unsure_only += 1
    return c

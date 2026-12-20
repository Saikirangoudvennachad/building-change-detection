# Scoring protocol for the hand-labelled NAIP boxes

[README](../../README.md) · [Robustness](../robustness.md) · [NAIP demo](../demo/README.md) · [Decision log](../decisions.md)

**Status:** this protocol, the areas and the boxes were fixed and committed **before any labelling**, and
**before any model was run on these areas**. Nothing here may change after labelling starts. If something turns
out to be wrong, the change and the reason go in a dated note at the end; the original text stays.

## Why

The three NAIP demo areas (Hutto, Manor, Princeton) have no labels, so the models' outputs there are described
by eye and with an OSM proxy only. This adds a small labelled check on imagery the models were not trained
on. The labelled areas are new and the models have never been run on them.

## Areas

Two new NAIP areas in Texas with visible new construction between 2018 and 2022. Neither is Hutto, Manor or
Princeton. Both use the same source and grid method as the [NAIP demo](../demo/README.md):
- Planetary Computer STAC, collection `naip`;
- bilinear resampling onto 0.5 m pixels in the CRS of the 2018 item, origin snapped to whole metres;
- 2048 × 2048 pixels (1024 m × 1024 m) centred on the point below;
- bands 1–3.

| Area | Centre (lon, lat) | Before (date) | After (date) |
|---|---|---|---|
| celina_tx | -96.8002, 33.3009 | `tx_m_3309642_se_14_060_20181126_20190301` (2018-11-26) | `tx_m_3309642_se_14_060_20220704` (2022-07-04) |
| iowa_colony_tx | -95.3859, 29.4931 | `tx_m_2909529_se_15_060_20181210_20190428`, `tx_m_2909537_ne_15_060_20181210_20190503` (2018-12-10) | `tx_m_2909529_se_15_060_20220914`, `tx_m_2909537_ne_15_060_20220914` (2022-09-14) |

**How they were picked:** I looked at 2018 and 2022 previews of six Texas growth areas at 2–4 m per pixel,
with no model output. The picks were Celina (new houses next to houses that already existed in 2018) and Iowa
Colony (a whole subdivision on former woodland). The other areas looked at were Forney, Leander, Kyle and
Fulshear.

## Boxes

The rule (`scripts/naip_labels.py boxes`):
1. Each area is cut into a 4 × 4 grid of 250 m × 250 m boxes (500 × 500 px), centred, which leaves a 24 px
   border unused. Box ids are `<area>_r<row>c<col>`, counted from the top left.
2. **Change score of a box:** the mean of |z₂₀₂₂ − z₂₀₁₈| over its pixels. z is luma
   (0.299 R + 0.587 G + 0.114 B), standardised over the whole area, separately for each image.
3. **Eligible ("the 2022 image visibly differs from 2018"):** the boxes scoring at or above the area's median,
   which is 8 of 16 per area.
4. **Draw:** two boxes per area, with `random.Random(42).sample` over the eligible ids in sorted order. The areas
   are drawn in the order celina_tx, then iowa_colony_tx.

The chosen boxes. All their scores, and the eligible lists, are in [boxes.json](boxes.json).

| Box | Bounds (lon/lat: W, S, E, N) | Change score |
|---|---|---|
| celina_tx_r1c0 | -96.805566, 33.300948, -96.802826, 33.303249 | 1.2074 |
| celina_tx_r1c1 | -96.802883, 33.300901, -96.800143, 33.303202 | 1.1726 |
| iowa_colony_tx_r1c0 | -95.391110, 29.493009, -95.388480, 29.495310 | 1.1502 |
| iowa_colony_tx_r2c0 | -95.391057, 29.490755, -95.388427, 29.493055 | 1.1712 |

## Labels

- **One labeller** (the developer), using `scripts/label_tool`. The tool never shows model output.
- **One point per new building:** a building present in the 2022 image and not in the 2018 image, with its
  centre inside the box. The point goes roughly on the building's centre. Buildings that cross the box edge
  are labelled only if their centre is inside. The tool shows 20 m of context outside the box, but takes
  points only inside it.
- **Unsure points** (shift-click): any case the labeller can't decide, such as:
  - a slab or frame with no roof;
  - a building that may have existed in 2018 under trees;
  - a shed that may or may not count;
  - two buildings that may be one.
- **What does not count as new:** a building in both images, even with a new roof colour; roads, pools and
  bare lots.
- **File format:** one GeoJSON file per box in `docs/naip-labels/raw/<box_id>.geojson`. Each is a
  FeatureCollection of Points in EPSG:4326, with properties `box_id`, `sure` (true/false) and the pixel
  position in the area grid.

## Models and settings (no tuning on these boxes)

| Model | File | Threshold (chosen on LEVIR-CD val) |
|---|---|---|
| Phase 1 U-Net | `exports/siamese_unet/int8_static/model.onnx` | 0.42 |
| Robust U-Net | `exports/siamese_unet_robust/int8_static/model.onnx` | 0.29 (mean over clean and degraded val) |
| SegFormer-B0 | `exports/segformer_b0/int8_static/model.onnx` | 0.27 |

**Settings for every model:**
- INT8 static, the default polygon cleanup, no `--match-histogram`;
- run with `bcd.geo.detect` on the whole 1024 m area, so boxes get normal context, not on the box alone;
- the models are run only after the labels are finished (`detect --labels-done`), and scored once
  (`score` refuses to overwrite `results.json`).

## Scoring (`src/bcd/pointscore.py`)

All geometry is computed in the area's UTM CRS. For each box:
- **Labelled points:** only points inside the box are used.
- **Predicted polygons in the box:** polygons whose centroid (of the whole, unclipped polygon) lies inside the
  box. So each polygon is counted in at most one box, and a polygon that only grazes the edge is not counted.
- **Found:** a sure point is found if it falls inside (or on the edge of) any predicted polygon, whether or not
  that polygon's centroid is in the box.
- **Correct:** a predicted polygon in the box is correct if it contains at least one sure point.
- **Unsure points neither help nor hurt:**
  - they never count toward recall;
  - a polygon with no sure point but at least one unsure point is left out of precision, counted neither
    correct nor wrong.
- **Recall** = found sure points / sure points.
- **Precision** = correct polygons / (polygons in the box − polygons with only unsure points).
- **F1** = 2PR / (P + R).
- **Houses per correct polygon** = sure points inside correct polygons / correct polygons. A value well above 1
  means neighbouring houses were merged into one polygon (merged rows).
- **Reported:**
  - per box, and pooled over the 4 boxes;
  - pooled numbers sum the counts first (micro average);
  - a ratio with a zero denominator is reported as n/a.
- **No bootstrap:** with n = 4 boxes, a bootstrap over boxes has only 35 distinct resamples, and its interval
  would mostly reflect which box was drawn. The results give the per-box values and say "n = 4 boxes".
  Differences between models are described, not tested.

## Caveats (to be repeated next to the results)

- **One labeller,** no second opinion and no agreement measure.
- **Points, not outlines:** this measures whether buildings were found and how many polygons are false. It
  does not measure outline quality (IoU), and a polygon that covers a house and a lot of garden still counts
  as correct.
- **Polygons on demolished buildings** count as wrong, because only new buildings are labelled.
- **NAIP only, 2 areas, 4 boxes of 250 m,** all suburban Texas housing. This does not generalise to other
  imagery, regions or building types.
- **The box rule favours change:** boxes were picked among the high-change half, so these numbers say little
  about false alarms in quiet areas.

## Reproduce

```bash
uv run python scripts/naip_labels.py fetch
uv run python scripts/naip_labels.py boxes                  # boxes.json + label-tool images
uv run python scripts/label_tool/serve.py                   # label; saves to docs/naip-labels/raw/
uv run python scripts/naip_labels.py detect --labels-done   # only after labelling
uv run python scripts/naip_labels.py score                  # once
```

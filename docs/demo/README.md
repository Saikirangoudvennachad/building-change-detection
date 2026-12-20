# Real-imagery demo: NAIP, Texas, 2018 → 2022

This page shows what the models trained on LEVIR-CD do on imagery they were not trained on. There is no
ground truth for these areas, so there is **no score**. The notes below describe what can be seen in the images.

**Imagery:** [NAIP](https://naip-usdaonline.hub.arcgis.com/) (National Agriculture Imagery Program), USDA Farm
Production and Conservation Business Center. NAIP imagery is in the U.S. public domain
([The National Map item information](https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/info/iteminfo)),
and USDA asks to be credited. The images were accessed through the
[Microsoft Planetary Computer](https://planetarycomputer.microsoft.com/dataset/naip) STAC API, collection `naip`.
Access is free and anonymous: no account and no requester-pays bucket.

> **Update:** this page shows the Phase 1 U-Net and SegFormer-B0. A U-Net retrained once with colour and blur
> augmentation finds 332, 66 and 416 polygons in Hutto, Manor and Princeton, mostly one per house. See
> [robustness](../robustness.md#6-results-on-naip-with-the-osm-precision-proxy-added-after-training).

## Areas

Each area is 2048 × 2048 pixels at 0.5 m, which is 1024 m × 1024 m (1.05 km²). I picked the areas by looking at
2018 and 2022 previews for visible new houses. Exact bounds and item metadata are in each folder's `source.json`.

| Area | Centre (lon, lat) | Before: NAIP item (date) | After: NAIP item(s) (date) |
|---|---|---|---|
| [hutto_tx](hutto_tx/) | -97.5330, 30.5363 | `tx_m_3009728_se_14_060_20181101_20190422` (2018-11-01) | `tx_m_3009728_se_14_060_20220611` (2022-06-11) |
| [manor_tx](manor_tx/) | -97.5333, 30.3440 | `tx_m_3009744_ne_14_060_20181101_20190426` (2018-11-01) | `tx_m_3009744_ne_14_060_20220611` (2022-06-11) |
| [princeton_tx](princeton_tx/) | -96.5093, 33.1697 | `tx_m_3309652_se_14_060_20181126_20190301` (2018-11-26) | `tx_m_3309652_se_14_060_20220704` and `tx_m_3309653_sw_14_060_20220704` (2022-07-04) |

**Resampling:** NAIP items are 4-band (R, G, B, NIR) cloud-optimised GeoTIFFs at 0.6 m in NAD83 / UTM zone 14N
(EPSG:26914). Both years were resampled onto one grid:
- the CRS of the "before" item;
- 0.5 m pixels, the model's training resolution;
- origin snapped to whole metres, 2048 × 2048 pixels centred on the point above;
- bilinear interpolation (GDAL warp through rasterio's `WarpedVRT`);
- bands 1–3 (RGB) only.

The Princeton "after" area crosses two NAIP items, which were mosaicked. Both items were flown on the same date.

## Results

Both models are INT8 static ONNX files. The thresholds were chosen on LEVIR-CD val, and the polygon cleanup
settings were chosen on LEVIR-CD val with the U-Net. Nothing was tuned on these images. Peak memory is the
resident memory of one `bcd detect` process (macOS `ru_maxrss`) on the 2048 × 2048 pair.

| Area | U-Net (default model): polygons | SegFormer-B0: polygons | SegFormer: median polygon area | Peak memory, U-Net / SegFormer |
|---|---|---|---|---|
| hutto_tx | 0 | 148 | 582 m² | 842 / 1,030 MB |
| manor_tx | 5 | 18 | 791 m² | 869 / 1,027 MB |
| princeton_tx | 0 | 227 | 518 m² | 868 / 1,031 MB |

In each image: NAIP 2018, NAIP 2022, then each model's polygons (magenta) drawn on the 2022 image.

![Princeton, TX](princeton_tx/before_after_detected.jpg)

![Hutto, TX](hutto_tx/before_after_detected.jpg)

![Manor, TX](manor_tx/before_after_detected.jpg)

Close-up of Princeton at full resolution: 350 m × 350 m, with SegFormer's polygons:

![Princeton close-up](princeton_tx/zoom.jpg)

### What the models got right and wrong

**U-Net INT8 static (the default model): it misses almost everything.**
- **Princeton and Hutto:** 0 polygons, although each area gained hundreds of new houses. On Princeton, its highest
  change probability is below 0.001.
- **Manor:** 5 small polygons. Four are false alarms on houses that already existed in 2018, on the east side;
  some of them have a different roof colour in 2022. The fifth is a correct hit: it covers part of one new
  apartment building in the north, where a farmhouse stood in 2018. The other new apartment buildings are missed.
- **Why:** this model reaches test F1 0.866 on LEVIR-CD, so the failure comes from the imagery, not the code.
  The GeoTIFF path gives masks identical to the PNG path on all 128 LEVIR-CD test pairs.

**SegFormer-B0 INT8 static: it finds most new houses, but not one polygon per house.**
- **Hits:** in Princeton and Hutto it covers most rows of new houses. The 2022 houses sit about 3 m apart, so
  neighbouring houses usually merge into one polygon per row segment. That is why the median polygon is 520–790 m²,
  while a single house here is about 200 m².
- **Unchanged areas:** it marks nothing on the cleared lots, new roads, the big-box store in Princeton or the
  houses that already existed in 2018.
- **Misses:**
  - houses with dark grey or black roofs (see the close-up);
  - several whole rows in the south and centre of Hutto, where many houses were still under construction in
    June 2022;
  - the new multi-storey apartment buildings in the north of Manor: only a few small polygons on about 8 buildings.
- **Outlines:** wobbly and not square. The cleanup settings were tuned for the U-Net's LEVIR-CD output.

### Domain shift

LEVIR-CD is Google Earth imagery of Texas from 2002–2018, and its regions include Manor and Kyle. So the
U-Net fails on the same kind of place it was trained on, seen through a different sensor. The differences:

| | LEVIR-CD (training) | NAIP (this demo) |
|---|---|---|
| Source | Google Earth mosaics | USDA aerial survey |
| Pixel size | 0.5 m | 0.6 m, resampled here to 0.5 m |
| Colour and processing | Google Earth's | different, and differs between NAIP years |
| Seasons | | November 2018 vs June–July 2022: brown vs green ground |

The U-Net was trained from random initial weights on 445 image pairs. SegFormer's encoder starts from ImageNet
weights. That is the most likely reason SegFormer transfers better here, but this demo does not prove it.

Fixing this would mean fine-tuning on labelled NAIP pairs, or training with stronger colour and blur
augmentation. That is not part of this project.

**Follow-up:** [why the U-Net misses these houses](../naip-diagnosis.md). It is input colour/contrast and
blur, tested without retraining.

## Open in geojson.io

Open [`princeton_tx/changes_segformer.geojson`](princeton_tx/changes_segformer.geojson) at
[geojson.io](https://geojson.io) (Open → File, or drag the file onto the map). Its 227 polygons should land on
the new streets of Princeton, TX. The files are RFC 7946 GeoJSON: EPSG:4326 longitude/latitude, and exterior
rings counter-clockwise. Each feature has these properties:
- `area_m2`, measured in EPSG:26914;
- `mean_confidence`, the mean change probability inside the polygon;
- `vertices`.

The `changes.geojson` files hold the U-Net output: empty for Hutto and Princeton.

## Reproduce

The trained models are not published, so this needs your own exports (see the [README](../../README.md#quick-start)).

```bash
uv run python scripts/naip_demo.py fetch    # STAC search + read -> exports/naip/<area>/{before,after}.tif (~8 MB each)
uv run python scripts/naip_demo.py detect   # `uv run bcd detect ...` for both models; commands in <area>/runs.json
uv run python scripts/naip_demo.py render   # the images and GeoJSON copies in docs/demo/<area>/
uv run python scripts/naip_demo.py check    # RFC 7946 checks of the GeoJSON files
```

The 0.5 m GeoTIFFs (about 8 MB each) are not committed. `fetch` rebuilds them from the item ids above.

# GeoTIFF input, map coordinates out

[README](../README.md) · [Phase 1](phase1.md) · [Phase 2](phase2.md) · [Phase 3](phase3.md) · [Phase 4](phase4.md) · [GeoTIFF input](geotiff.md) · [NAIP demo](demo/README.md) · [Data and license](data-and-license.md)

LEVIR-CD PNGs have no georeferencing, so Phase 4 returned polygons in pixel coordinates. This step adds a
before/after **GeoTIFF** pair as input, from the command line and from the web service. The output is GeoJSON in
**EPSG:4326** ([RFC 7946](https://datatracker.ietf.org/doc/html/rfc7946)), with each building's area in m² and
its mean confidence. Code: `src/bcd/geo.py`, `src/bcd/cli.py`, and the GeoTIFF branch of `src/bcd/service.py`.
It uses [rasterio](https://rasterio.readthedocs.io/) 1.5.2, whose wheel bundles GDAL 3.12.2.

## Command line

```bash
uv run bcd detect BEFORE.tif AFTER.tif -o changes.geojson [--model PATH] [--mask-out mask.tif] [--threads N] [--block PX]
```

- **Model:** `--model`, else `$BCD_MODEL`, else `exports/siamese_unet/int8_static/model.onnx`. The threshold is read
  from `threshold.json` next to the model. **No model is shipped**: train and export one first (see the
  [README quick start](../README.md#quick-start)).
- **Mask output:** `--mask-out` writes the raw thresholded mask, before polygon cleanup, as a 1-band uint8 GeoTIFF
  (1 = change). It has the source CRS, transform and size.
- **Summary:** printed as one JSON line on stdout, with building count, total area, pixel size, CRSs, model version,
  seconds and peak memory. Warnings go to stderr. The exit code is 2 for input errors and for a missing model.

## What is checked

The pair must be readable without reprojecting anything. Nothing is resampled silently.

| Check | Error code |
|---|---|
| 3 bands (RGB). NAIP's 4th band (NIR) must be dropped first | `unsupported_bands` |
| uint8 (0–255 per channel), as in training | `unsupported_dtype` |
| a CRS and a non-identity geotransform | `not_georeferenced` |
| the same CRS in both files | `crs_mismatch` |
| the same width and height | `size_mismatch` |
| the same pixel grid: all four image corners within 1/1000 pixel | `transform_mismatch` |

**Pixel size warning:** the model was trained at 0.5 m. If the ground size of a pixel at the image centre is
outside 0.4–0.625 m (0.5 m × or ÷ 1.25), a warning is printed and included in the output. The run is not
blocked.

## Histogram matching (opt-in)

`--match-histogram` (CLI) or `match_histogram=true` (service form field; default from `BCD_MATCH_HISTOGRAM`,
false) first matches each image's colour histogram to LEVIR-CD train (`bcd.histmatch`).
- **Method:** histogram specification per channel, as in the [NAIP diagnosis](naip-diagnosis.md#2-colour-and-brightness-histogram-matching).
- **Reference:** the 3 × 256 pixel counts in `src/bcd/assets/levir_train_histogram.json`. These are counts only,
  no images.
- **GeoTIFFs:** the lookup tables come from each file's whole-image histogram, read block by block, and are then
  applied to every block.

**It is off by default** because it hurts on clean LEVIR-CD. On val, the U-Net INT8 static model's F1 drops from
**0.8721 to 0.8054** (−0.067), far outside the 0.002 tolerance set for making it the default. On the NAIP areas
it helps: the U-Net went from 0 / 5 / 0 to 170 / 32 / 97 polygons (see the diagnosis).

## How it runs

- **Any size:** sides that are not multiples of 256 are padded by mirror reflection (edge pixel not repeated) up
  to the next multiple of 256. The model runs on the padded image, and the result is cropped back.
- **Windows:** the image is read and run in square blocks (default 1024 px, which is 16 tiles of 256 px, the
  same batch as a LEVIR-CD pair). This bounds the input pixels and the model's tensors in memory. The padding is
  defined on the whole image, so the result does not depend on the block size (tested).
- **What stays in memory:** the full-size mask (1 byte per pixel), the probability (float16, 2 bytes per pixel)
  and the connected-component labels used for tracing are kept for the whole image. Polygons can then cross
  block borders. Memory therefore still grows with the image, at about 9 bytes per pixel (measured below).
- **Nodata:** pixels that are nodata in either file are never marked as change.
- **Polygons:** the same cleanup and tracing as the PNG path (see [Phase 4](phase4.md)), with the settings
  chosen on LEVIR-CD val, in pixels. Pixels are mapped to the source CRS with the file's affine transform, then
  to EPSG:4326 (`rasterio.warp.transform_geom`).
- **Output geometry:** coordinates are rounded to 7 decimals, about 1 cm. Exterior rings are counter-clockwise
  and holes clockwise.
- **Areas** (`area_m2`) are measured in a projected CRS:
  - the source CRS if it is projected, converted to metres if its unit is not the metre;
  - otherwise, the WGS 84 UTM zone of the image centre.
  - Mercator sources (such as EPSG:3857) also use UTM, because Mercator's scale grows with latitude.
- **Feature properties:**
  - `id`, `area_m2`;
  - `mean_confidence`: the mean change probability of the pixels whose centre is inside the polygon;
  - `vertices`.
- **`metadata` member:** a foreign member that viewers ignore. It records the source and area CRSs, pixel size,
  model version, threshold, cleanup settings, building count, total area and warnings.

## Checks on real runs

**Same masks as the PNG path.** `scripts/geotiff_checks.py parity` writes each of the 128 LEVIR-CD test pairs as
a GeoTIFF on an arbitrary UTM 14N grid (0.5 m, lossless). It then compares the GeoTIFF path's raw mask with the
C++ program's masks from Phase 3, using the U-Net INT8 static model:

| Block size | Pixels compared | Pixels that differ |
|---|---|---|
| 1024 | 134,217,728 | **0** |
| 256 | 134,217,728 | **0** |

**Peak memory** (`scripts/geotiff_checks.py memory`): square mosaics of LEVIR-CD test pairs, `bcd detect` with
the U-Net INT8 static model, block 1024, one fresh process per size. The figure is the peak resident memory of
the process (macOS `ru_maxrss`), interpreter and runtime included. Mac on AC power.

| Image | Megapixels | Ground area at 0.5 m | Peak memory | Polygons |
|---|---|---|---|---|
| 1024 × 1024 | 1.05 | 0.26 km² | 502 MB | 12 |
| 2048 × 2048 | 4.19 | 1.05 km² | 872 MB | 306 |
| 4096 × 4096 | 16.8 | 4.19 km² | 1,075 MB | 486 |
| 8192 × 8192 | 67.1 | 16.8 km² | 1,436 MB | 2,979 |

From 4 to 67 megapixels, memory grows by about 560 MB for 63 megapixels, about 9 bytes per pixel. On the
2048 × 2048 [NAIP demo](demo/README.md) pairs, peak memory was 842–869 MB with the U-Net and 1,027–1,031 MB with
SegFormer-B0.

## Service

`POST /predict` accepts two GeoTIFFs in the same form fields as PNGs (`before`, `after`), recognised by their TIFF
magic bytes. It runs the same checks and the same block-wise inference as the command line. Differences from the
PNG path:

- any size up to `BCD_MAX_SIDE` (sides need not be multiples of 256);
- `geojson` is in EPSG:4326 with `area_m2` and `mean_confidence` per feature;
- `image` has `"format": "geotiff"` and the `crs`;
- `warnings` lists any pixel-size warning;
- `include_mask=true` still returns the raw mask as a PNG.

Extra error codes, each with a test:

| Status | `error` | When |
|---|---|---|
| 422 | `format_mismatch` | one file is a GeoTIFF and the other a PNG or JPEG |
| 422 | `transform_with_geotiff` | the `transform` field is sent with GeoTIFFs, which carry their own georeferencing |
| 422 | `unsupported_bands`, `unsupported_dtype`, `not_georeferenced`, `crs_mismatch`, `size_mismatch`, `transform_mismatch` | see [What is checked](#what-is-checked) |
| 400 | `undecodable` | the TIFF cannot be read |
| 413 | `too_large` | a side is larger than `BCD_MAX_SIDE` |

```bash
curl -s -F before=@before.tif -F after=@after.tif http://localhost:8000/predict
```

CI's container smoke test sends a 400 × 300 GeoTIFF pair to the image and checks for an EPSG:4326 response.

## Tests

`tests/test_geo.py` uses no trained weights. It uses a stub model that marks the pixels where the two images
differ, plus a random-weight ONNX export. The tests:

- **Square in UTM 14N:** a 50 m × 50 m square on a 600 × 700 px image (padded inside). The output polygon's
  four corners must match the expected longitude and latitude within **1e-6 degree** (about 0.1 m). The expected
  values come from the transform by hand, then rasterio's PROJ. The area must be 2,500 m² within **1%**.
- **Square in EPSG:4326:** the corners are known exactly (within 1e-7 degree). The area is compared, within 1%,
  with the area from the WGS 84 meridional and prime-vertical radii.
- **The other checks:**
  - every pair error in the table above;
  - the pixel-size warning;
  - nodata handling;
  - reflection indices;
  - padding and block-size invariance against a whole-image run;
  - the command line (GeoJSON and a georeferenced mask GeoTIFF; missing model; CRS mismatch);
  - the service (EPSG:4326 response, 422s, the `format` field in the confidence log).

## Reproduce

```bash
uv run pytest -q tests/test_geo.py
uv run python scripts/geotiff_checks.py parity      # needs data/ and exports/siamese_unet/int8_static (Phase 3)
caffeinate -i uv run python scripts/geotiff_checks.py memory
uv run python scripts/naip_demo.py fetch && uv run python scripts/naip_demo.py detect   # the NAIP demo
```

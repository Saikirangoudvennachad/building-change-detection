# The map page (GitHub Pages)

[README](../README.md) · [Robustness](robustness.md) · [NAIP demo](demo/README.md) · [Decision log](decisions.md)

**Live:** https://saikirangoudvennachad.github.io/building-change-detection/

The page shows the three NAIP demo areas with a 2018/2022 swipe and each model's outlines. The outlines are
the plain (no histogram matching) INT8 static outputs of `scripts/naip_compare.py run`, the same ones as in
[robustness, section 6](robustness.md#6-results-on-naip-with-the-osm-precision-proxy-added-after-training).
The page holds no model files and no LEVIR-CD images.

## How it is built

`site/` is static and committed. The Pages workflow (`.github/workflows/pages.yml`) runs the site check and
deploys the folder as it is. There is no build step on GitHub.

- **Libraries** (`scripts/build_site.py vendor`): Leaflet 1.9.4 (BSD-2-Clause), Atkinson Hyperlegible 5.3.1 and
  IBM Plex Mono 5.3.2 (SIL OFL 1.1, from Fontsource). Each is downloaded from its npm registry tarball, checked
  against the registry's sha512 integrity value, and copied into `site/vendor/` with its licence file. The page
  loads nothing from a CDN.
- **Imagery** (`scripts/build_site.py data`): each area's before and after GeoTIFF is 0.5 m in NAD83 / UTM zone
  14N.
  - It is reprojected with `rasterio.warp.reproject` (bilinear) to Web Mercator (EPSG:3857), 1,400 px wide over
    the area's 3857 bounding box (about 0.7 m of ground per pixel).
  - It is saved as WebP (quality 70). An alpha channel covers the corners outside the rotated UTM square.
  - The image is linear in Web Mercator, so Leaflet's `imageOverlay` places it exactly from its corner
    coordinates.
- **Outlines:** coordinates are rounded to 6 decimals (about 0.1 m), and only `area_m2` and `mean_confidence`
  are kept.
- **No basemap:** no OpenStreetMap tiles are loaded. The page shows OSM-derived figures (the precision proxy),
  credited under ODbL.

## Design choices

- **Quality line:** it reads like a survey sheet, with the imagery first, the measured numbers beside it, and
  nothing claimed that was not measured.
- **Type:** Atkinson Hyperlegible for text, because it was drawn for legibility. IBM Plex Mono for measured
  figures only, which is the page's one highlight idea.
- **Outline colours:** Okabe-Ito orange (Phase 1 U-Net), sky blue (robust U-Net) and reddish purple (SegFormer).
  - They stay distinct with the common colour-vision deficiencies.
  - Each model also has its own dash pattern (dashed, solid, dotted), so colour is not the only cue.
  - A dark halo keeps them visible on pale ground.
- **Swipe:** the outlines are clipped with the 2022 photo, because they come from it. The left of the line
  shows the 2018 photo alone.
- **Contrast** (WCAG 2.2, computed):

| Pair | Ratio |
|---|---|
| text #0f1b24 on background #eef2f4 | 15.50 |
| muted text #45535d on background #eef2f4 | 7.04 |
| white on accent #0a5a8f (selected area button) | 7.31 |
| accent / focus ring #0a5a8f on background | 6.49 |
| line #6b7a85 (button and table borders) on background | 3.93 |

## Checks

- **CI** (`scripts/check_site.py`, in both workflows):
  - the expected files exist, including the licences;
  - the JSON and all 9 GeoJSON files parse, and the feature counts match;
  - every local link and every link to a file in this repo resolves;
  - only page file types are present, and the site is under 5 MB.
- **In a browser** (Playwright, Chromium):
  - no horizontal scroll at 390 px or 1440 px;
  - no console errors;
  - the swipe and the area buttons work from the keyboard, and the map takes arrow keys and +/−;
  - clicking an outline opens a popup with its area and mean confidence;
  - with `prefers-reduced-motion: reduce`, map animations and CSS transitions are off.
- **Not keyboard accessible:** the outlines themselves are drawn on a canvas and need a pointer for their popups.
  The table next to the map gives the same figures per model.

**Page weight:**
- first load (Princeton, with the two models that start switched on): 0.74 MB in 14 files;
- every file of the site, as if all three areas and all three models are opened: 1.87 MB.

## Reproduce

```bash
uv run python scripts/naip_compare.py run    # outlines (needs the INT8 exports and scripts/osm_check.py fetch)
uv run python scripts/build_site.py vendor
uv run python scripts/build_site.py data
python3 scripts/check_site.py
uv run python -m http.server 8790 -b 127.0.0.1 -d site   # preview at http://127.0.0.1:8790/
```

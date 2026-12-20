# Why the U-Net misses the new houses on NAIP

[README](../README.md) · [NAIP demo](demo/README.md) · [GeoTIFF input](geotiff.md) · [OSM check](osm-check.md) · [Robustness](robustness.md) · [Decision log](decisions.md)

> **Follow-up ([robustness benchmark](robustness.md)):** the two causes found here were turned into labelled
> degraded copies of LEVIR-CD val and test, and the U-Net was retrained once with augmentation for them. On test
> with colour plus blur, F1 went from 0.0083 (Phase 1 U-Net) to 0.7862 (robust U-Net). The cost is 0.023 on clean
> test F1. On NAIP, the robust U-Net finds 332, 66 and 416 polygons in Hutto, Manor and Princeton. Histogram matching
> is available as `--match-histogram` but is off by default: it cost the Phase 1 U-Net 0.067 clean val F1.

On the [NAIP demo](demo/README.md), the U-Net INT8 static model returned 0, 5 and 0 polygons where hundreds of
houses were built. This page tests explanations for that **without retraining anything**. Nothing here is a
score on held-out data:
- the NAIP areas have no labels;
- the labelled checks use LEVIR-CD **val** only, never test;
- the histogram reference uses LEVIR-CD **train** only.

All numbers come from `scripts/naip_diagnose.py` (commands at the end). The models are the INT8 static U-Net
(threshold 0.42) and SegFormer-B0 (threshold 0.27), as in the demo.

## 1. The input itself

**Band order and value range are as the model expects.**
- **NAIP source files:** 4 bands, which the STAC metadata (`eo:bands`) and GDAL's colour interpretation both
  give as Red, Green, Blue, NIR. Type uint8.
- **Demo files:** bands 1–3, tagged red, green, blue, uint8. Values span 21–255.
- **The model's input:** `bcd.infer` normalises R, G, B with the ImageNet statistics, exactly as for the LEVIR-CD
  PNGs, which PIL also decodes as RGB.
- **Check:** the GeoTIFF path gives masks identical to the PNG path on all 128 LEVIR-CD test pairs
  ([GeoTIFF input](geotiff.md#checks-on-real-runs)).

**The statistics are not alike.** These are the uint8 values given to the model, after resampling to 0.5 m
(bilinear):
- **Brightness** is luma, Y = 0.299 R + 0.587 G + 0.114 B.
- **Sharpness** is the mean absolute difference between neighbouring luma values. Because that also grows with
  contrast, the last column divides it by the luma standard deviation.

| Images | Mean R, G, B | Std R, G, B | Normalised mean R, G, B | Luma 1% / 50% / 99% | Luma std | Sharpness | Sharpness ÷ luma std |
|---|---|---|---|---|---|---|---|
| LEVIR-CD train, A and B (933 M pixels) | 101, 100, 85 | 50, 48, 44 | −0.38, −0.28, −0.32 | 5 / 93 / 244 | 47.9 | 12.9 | **0.269** |
| Hutto 2018 | 124, 122, 112 | 21, 16, 14 | 0.00, 0.10, 0.15 | 60 / 123 / 162 | 17.4 | 2.9 | 0.169 |
| Hutto 2022 | 154, 145, 137 | 36, 34, 37 | 0.52, 0.51, 0.58 | 58 / 146 / 207 | 34.7 | 3.0 | 0.088 |
| Manor 2018 | 121, 123, 112 | 35, 29, 28 | −0.05, 0.12, 0.16 | 45 / 123 / 199 | 30.5 | 3.8 | 0.124 |
| Manor 2022 | 144, 140, 128 | 40, 34, 38 | 0.34, 0.42, 0.42 | 66 / 143 / 209 | 35.7 | 2.6 | 0.073 |
| Princeton 2018 | 134, 132, 122 | 38, 35, 33 | 0.17, 0.28, 0.33 | 59 / 133 / 209 | 35.4 | 3.6 | 0.103 |
| Princeton 2022 | 146, 147, 136 | 50, 45, 46 | 0.39, 0.54, 0.57 | 57 / 150 / 227 | 46.4 | 3.1 | 0.066 |

![Brightness histograms](diagnosis/brightness_histograms.png)

**What the table shows:**
- **Brighter:** NAIP is brighter than LEVIR-CD (median luma 123–150 vs 93).
- **Less blue:** blue is closer to red and green.
- **Narrower range:** no dark shadows below luma ~45. Hutto 2018 also has much lower contrast (luma std 17 vs 48).
- **Less sharp:** contrast-normalised sharpness is **2.5× lower** on average (0.104 vs 0.269), and 0.066–0.088
  on the 2022 images, which are full of houses.
- **Caveat on sharpness:** this measure also depends on scene content, and it was taken after my bilinear
  resampling from 0.6 m to 0.5 m, which smooths a little.

## 2. Colour and brightness: histogram matching

**Method:** classic histogram specification, per channel, for each NAIP image on its own.
- **Reference:** the pooled 256-bin histogram of every LEVIR-CD train pixel (A and B, 445 pairs).
- **Mapping:** the lookup table LUT[v] is the smallest level r with CDF_ref(r) ≥ CDF_image(v). This maps the
  image's cumulative distribution onto the reference's.
- **Then:** the same models, thresholds and cleanup run on the matched pairs.

| Input | Model | Hutto: polygons / max p | Manor: polygons / max p | Princeton: polygons / max p |
|---|---|---|---|---|
| bilinear 0.5 m (the demo) | U-Net | 0 / 0.963 | 5 / 0.998 | 0 / 0.0001 |
| **histogram-matched** | **U-Net** | **170** / 0.9995 | **32** / 1.000 | **97** / 1.000 |
| bilinear 0.5 m (the demo) | SegFormer (control) | 148 / 1.000 | 18 / 1.000 | 227 / 1.000 |
| histogram-matched | SegFormer (control) | 147 / 1.000 | 29 / 1.000 | 246 / 1.000 |

"Max p" is the highest change probability anywhere in the area. Share of pixels marked as change by the U-Net:
0.007% → 4.3% (Hutto), 0.09% → 0.88% (Manor), 0% → 2.0% (Princeton).

**What the matched U-Net finds**, by eye on the images below (each panel: matched 2018, matched 2022, U-Net,
SegFormer):

| Area | Finds | Misses | False alarms |
|---|---|---|---|
| Princeton | Mostly **one polygon per house**, in the north-west rows | Most of the large eastern block, whose houses have darker roofs (SegFormer covers it) | None visible |
| Hutto | Single houses spread over the whole subdivision, roughly a third of the new ones by eye | Many houses | A few possible ones, near the construction pads and the top-left corner |
| Manor | Part of the new row houses in the south-west; a few spots on the new apartment buildings | Most of the row houses | About 6 small polygons on houses that already existed in 2018 (east side) |

SegFormer, the control, barely changes. Its polygons still merge neighbouring houses into rows.

![Princeton, matched](diagnosis/histmatch_princeton_tx.jpg)
![Hutto, matched](diagnosis/histmatch_hutto_tx.jpg)
![Manor, matched](diagnosis/histmatch_manor_tx.jpg)

## 3. Resampling

Both years were fetched again from the same NAIP items with nearest-neighbour and cubic resampling to 0.5 m.
They were also fetched at the native **0.6 m** with nearest neighbour, which means no interpolation: the same
1024 m × 1024 m area, 1707 × 1707 pixels. U-Net only, no histogram matching:

| Resampling | Hutto: polygons / max p | Manor: polygons / max p | Princeton: polygons / max p |
|---|---|---|---|
| bilinear 0.5 m (the demo) | 0 / 0.963 | 5 / 0.998 | 0 / 0.0001 |
| cubic 0.5 m | 4 / 0.989 | 7 / 0.999 | 1 / 0.997 |
| nearest 0.5 m | 24 / 0.997 | 7 / 0.9995 | 5 / 0.997 |
| **native 0.6 m, nearest** | **99** / 0.9995 | **9** / 0.9995 | **37** / 0.9985 |

![Princeton, resampling](diagnosis/resampling_princeton_tx.jpg)
![Hutto, resampling](diagnosis/resampling_hutto_tx.jpg)

**What it shows:**
- **Cubic** behaves like bilinear.
- **Nearest at 0.5 m** adds a few correct single houses.
- **Native 0.6 m** finds many more correct single houses:
  - Hutto: scattered across the subdivision;
  - Princeton: in the north-west and southern rows;
  - Manor: some of the new south-west row houses.
- **Caveat on the 0.6 m result:** at 0.6 m houses are about 17% smaller in pixels than in training, yet this
  still beats the interpolated 0.5 m images. Interpolation smoothing costs the U-Net more than the scale
  mismatch does. The pixel size, 0.6 m, is inside the 0.4–0.625 m warning band, so no warning.

## 4. Inside the U-Net

**before = after is not informative for this architecture.** The U-Net sees the inputs only through
|f(before) − f(after)| at each scale. So identical inputs give exactly the same logit everywhere (−25.17), on
LEVIR-CD and NAIP alike, and swapping before and after changes nothing (checked). This cannot tell a broken
input from a working one, so the next two checks look at what the input produces.

**Logits on real pairs:** the threshold 0.42 is a logit of −0.32.

| Pairs | Mean logit | 99th percentile | 99.9th percentile | Max | Share above threshold |
|---|---|---|---|---|---|
| LEVIR-CD val (64 pairs) | −18.6 | **+6.4** | +9.1 | +14.0 | 4.1% |
| Hutto | −20.6 | −12.6 | −5.5 | +3.3 | 0.007% |
| Manor | −22.0 | −11.9 | −1.2 | +6.0 | 0.09% |
| Princeton | −20.6 | −13.8 | −12.2 | −9.3 | 0% |

**Encoder activations and feature differences:** these come from the FP32 U-Net (`runs/siamese_unet/best.pt`).
The values are means over channels and pixels. On LEVIR-CD val, the label is max-pooled to each scale to split
changed from unchanged pixels.

| | Mean \|activation\|, scales 0–4 | Mean \|f(before) − f(after)\|, scale 3 | Same, deepest scale 4 |
|---|---|---|---|
| LEVIR-CD val | 0.33, 0.31, 0.24, 0.39, 0.22 | changed **1.00**, unchanged 0.36 | changed **0.76**, unchanged 0.23 |
| NAIP, bilinear (3 areas) | 0.22–0.26, 0.28–0.30, 0.20–0.25, 0.36–0.43, 0.14–0.23 | all pixels 0.27–0.33, 99th percentile 0.75–0.77 | all 0.17–0.26, 99th percentile **0.51–0.58** |
| NAIP, histogram-matched | similar | all 0.35–0.45, 99th percentile 0.91–0.96 | all 0.22–0.34, 99th percentile 0.64–0.83 |

**What it shows:**
- **Activations are normal:** on NAIP they sit in the same range as on LEVIR-CD. Nothing is saturated or
  collapsed, so the input is not broken.
- **The change signal is too weak:** at the deepest scale, even the 99th percentile of NAIP feature differences
  (0.51–0.58) is below the *average* difference at LEVIR-CD changed pixels (0.76). The U-Net does respond to
  NAIP changes: its logits rise from the −25.2 floor to a mean of about −21, with a tail up to +6. But the
  signal stays far below what it learned to call a building change.
- **Matching strengthens it:** histogram matching raises those differences, consistent with section 2.

## 5. The reverse check, with labels: LEVIR-CD val made to look like NAIP

If brightness/contrast and blur cause the failure, then giving the *labelled* LEVIR-CD val images NAIP's
properties should reproduce it.
- **Contrast/colour:** match each val image to the pooled histogram of the six NAIP images, the same method as
  section 2 in reverse.
- **Blur:** a Gaussian with σ = 1.5 px. That is the value in {0.5, 0.75, 1, 1.25, 1.5, 2, 2.5, 3} whose
  contrast-normalised sharpness on 16 val images (0.102) is closest to the NAIP mean (0.104). It is matched on an
  image statistic, not on a score.
- **Model:** U-Net INT8 static at its own threshold 0.42, all 64 val pairs.

| Val input | Val F1 | Precision | Recall |
|---|---|---|---|
| as is | **0.8721** | 0.879 | 0.866 |
| histogram-matched to NAIP | 0.6372 | 0.857 | 0.507 |
| Gaussian blur σ = 1.5 | 0.3572 | 0.927 | 0.221 |
| **both** | **0.0056** | 0.923 | **0.003** |

With both properties, the U-Net finds 0.3% of the changed pixels, and the few it marks are still mostly right.
That is the same "almost nothing, but rarely wrong" behaviour as on NAIP.

## Conclusion

**Supported, strongly:** the U-Net fails on NAIP because the input looks different from LEVIR-CD in two ways it
is very sensitive to.
- **Colour/contrast:** NAIP is brighter and lower in contrast, with no deep shadows.
- **Sharpness:** NAIP is 2.5× less sharp after normalising for contrast. Bilinear upsampling to 0.5 m adds to this.

**The evidence:**
- Each property alone, applied to labelled LEVIR-CD val, cuts the U-Net's recall: to 0.51 (colour) and 0.22 (blur).
- Together they cut it to 0.003, reproducing the NAIP failure on labelled data.
- On NAIP, fixing either one partly restores detections: histogram matching gives 0/5/0 → 170/32/97 polygons, and
  avoiding interpolation gives 99/9/37. By eye these are mostly correct single houses.
- The input is not broken: band order is right, activations are in range, and the GeoTIFF path equals the PNG
  path on LEVIR-CD.
- SegFormer, as the control, is almost unaffected by histogram matching, consistent with an ImageNet-pretrained
  encoder.

**What it does not rule out or measure:**
- **No scores on NAIP:** there are no labels there. The polygon counts and "by eye" descriptions are not recall
  or precision.
- **Season and content:** November 2018 vs June 2022, brown vs green ground, and NAIP roofs, shadows and sun angle
  differ from LEVIR-CD. These are not separated from colour and blur here. Histogram matching changes colour
  globally, not per material.
- **Blur is not shown to be the only image-quality difference:** the blur check uses a Gaussian. Real NAIP
  softness, compression and sensor noise may differ from it, and my sharpness measure depends partly on scene
  content.
- **Matching does not fully close the gap:** the dark-roofed eastern Princeton block and many Hutto houses are
  still missed after matching. So colour and blur do not explain all of the failure.
- **No fix is chosen here:** nothing was tuned. Using histogram matching or native resolution as a permanent
  preprocessing step would be a choice, and it needs to be made on separate dev areas and checked on report
  areas. Labels for such areas are not yet available ([OSM check](osm-check.md)).

## What happened next

The fix was made in two parts, both in [robustness.md](robustness.md):
- an inference-time option, `--match-histogram`, off by default;
- one retrain of the U-Net with photometric and blur augmentation, chosen on clean plus degraded val.

The "no fix is chosen here" point above was written before those steps.

## Reproduce

```bash
uv run python scripts/naip_demo.py fetch                 # the demo inputs (bilinear 0.5 m)
uv run python scripts/naip_diagnose.py stats             # section 1 (exports/naip_diag/stats.json)
uv run python scripts/naip_diagnose.py variants          # histogram-matched copies; nearest, cubic, native 0.6 m refetches
uv run python scripts/naip_diagnose.py run               # sections 2 and 3 (runs.json)
uv run python scripts/naip_diagnose.py logits            # section 4, logits (logits.json)
uv run python scripts/naip_diagnose.py features          # section 4, encoder features (features.json; needs runs/siamese_unet/best.pt)
uv run python scripts/naip_diagnose.py degrade           # section 5 (degrade.json; LEVIR-CD val)
uv run python scripts/naip_diagnose.py figures           # docs/diagnosis/*
```

# Robustness benchmark and the robust U-Net

[README](../README.md) · [NAIP diagnosis](naip-diagnosis.md) · [NAIP demo](demo/README.md) · [Decision log](decisions.md)

The [NAIP diagnosis](naip-diagnosis.md) found that NAIP's colour/contrast and softness break the U-Net. This
page turns those findings into a **labelled** benchmark on LEVIR-CD and records **one** retrain of the U-Net with
augmentation for them.

**Order of work:** everything in sections 1–3 was fixed and committed **before the robust training run
started.** Results are added below them afterwards.

## 1. The benchmark (fixed before training)

Degraded copies of LEVIR-CD **val** (64 pairs) and **test** (128 pairs), with the original labels
(`src/bcd/degrade.py`). The parameters come from the six NAIP demo images:

| Set | Degradation |
|---|---|
| clean | none |
| colour | each image histogram-matched (per channel) to the pooled histogram of the six NAIP demo images (`src/bcd/assets/naip_demo_histogram.json`) |
| blur | Gaussian blur, σ = 1.5 px: the value whose contrast-normalised sharpness on val is closest to NAIP's (diagnosis, section 5) |
| both | colour, then blur |

**Check:** the U-Net INT8 static model's val F1 on these sets, computed with `bcd.evaluate`, is 0.6372, 0.3572
and 0.0056. That reproduces the diagnosis exactly.

**Existing models on test, scored once:** the PyTorch checkpoints from Phases 1 and 2, each at its own
val-selected threshold. The clean column is the original Phase 1/2 test evaluation, not re-scored.

| Model | Threshold (val) | Test F1, clean | colour | blur | both |
|---|---|---|---|---|---|
| Siamese U-Net (Phase 1) | 0.45 | **0.8660** | 0.6578 | 0.3672 | **0.0083** |
| SegFormer-B0 (Phase 2) | 0.42 | 0.8573 | 0.8131 | 0.7936 | 0.5875 |

On "both", the U-Net's test recall is 0.0042. That is the NAIP failure, now measured with labels.

## 2. The robust U-Net recipe (fixed before training)

**Same as Phase 1:** Siamese U-Net (1.94 M parameters), AdamW (lr 1e-3, weight decay 1e-4), one-cycle schedule,
40 epochs × 7,120 random 256 × 256 crops, batch 16, BCE + Dice loss, seed 42, flips and 90° rotations.

**One change:** the Phase 1 photometric jitter (contrast 0.8–1.2, brightness ±20) is replaced by `RobustAug`
(`src/bcd/data.py`). It is drawn independently for the before and after image:

| Step | Probability | Range |
|---|---|---|
| saturation (blend with luma) | 0.8, with the next three | 0.5 – 1.2 |
| gamma | (same draw) | 0.7 – 1.4 |
| contrast about the crop's mean luma | (same draw) | 0.35 – 1.15 |
| brightness shift (0–255 units) | (same draw) | −20 – +60 |
| Gaussian blur σ | 0.5 | 0.5 – 2.0 px |

**Why these ranges:** they target the measured NAIP statistics, as 256 px crops, 5th / 50th / 95th percentile
(`scripts/robustness.py aug-coverage`):

| Crops | Luma median | Luma std | Sharpness ÷ luma std |
|---|---|---|---|
| LEVIR-CD train, Phase 1 input | 69 / 112 / 160 | 12.7 / 42.5 / 71.2 | 0.200 / 0.330 / 0.620 |
| LEVIR-CD train with RobustAug | 66 / 126 / 192 | 7.6 / 27.4 / 61.6 | 0.083 / 0.229 / 0.541 |
| NAIP demo images (384 crops) | 88 / 134 / 177 | 7.0 / 25.6 / 41.2 | 0.070 / 0.131 / 0.353 |

Inside the 1st–99th percentile range of the augmented crops lie:
- 99.7% of NAIP crops for luma median;
- 98.4% for luma std;
- 95.8% for sharpness.

**Not identical to the benchmark:** the "colour" benchmark uses histogram matching, which the augmentation does
not use. The "blur" benchmark is a Gaussian, and σ = 1.5 lies inside the augmented blur range. So the blur
columns partly test a transform family the model has seen.

**One run, no augmentation search.**

```bash
caffeinate -i uv run python -m bcd.train --model siamese_unet --epochs 40 --batch-size 16 --lr 1e-3 --seed 42 \
    --workers 6 --out runs/siamese_unet_robust --resume --robust-aug --tag robust \
    --val-extra colour=data/LEVIR-CD-degraded/colour --val-extra blur=data/LEVIR-CD-degraded/blur \
    --val-extra both=data/LEVIR-CD-degraded/both
```

## 3. Selection rules (fixed before training)

- **Checkpoint:** the epoch with the highest **mean val F1 over the four val sets** (clean, colour, blur, both),
  each at threshold 0.5 and weighted equally. Phase 1 used clean val F1 at 0.5.
- **Threshold:** the value in 0.05–0.95 (step 0.01) that maximises the **mean of the four val F1s**
  (`bcd.select_threshold` with four `--data` roots).
- **INT8 static export** (for NAIP and the service): exported and calibrated as in Phase 3 (256 train tiles,
  seed 42). Its threshold is re-selected by the same four-set rule.
- **Test, scored once per final model:**
  - the PyTorch checkpoint on clean, colour, blur and both;
  - the INT8 static export on clean test only (for the README's INT8 column).
- **NAIP:** INT8 static, with and without `--match-histogram`, on the three demo areas. These are described by eye
  and with the OSM proxy below, not scored against labels.

## 4. OSM precision proxy (definition fixed before use)

For each model, area and setting: the **share of predicted polygons that touch no current OSM building**.
- **Current OSM:** the Overpass snapshot of 2026-12-20 in `docs/osm/counts.json`.
- **Touch:** the predicted polygon intersects an OSM building footprint buffered by 2 m, to absorb misregistration
  between NAIP and the imagery OSM was traced from.
- **Lower is better, but it is only a proxy.** A non-touching polygon can still be correct, for example a
  building that OSM hasn't mapped, or one demolished before the OSM snapshot. A touching polygon can still be
  wrong: it may cover an existing (unchanged) building, a garden next to a house, or be far too large.
- **OSM gives no recall here**, as decided after the [OSM check](osm-check.md).

## 5. Results: the robust U-Net (added after training)

**Training:** 40 epochs, 3.05 h on the M4 GPU (sum of `train_seconds` in `metrics.jsonl`), on AC power, run from
commit `77d87b3`.
- **Checkpoint:** epoch 34 by the rule above (mean val F1 at 0.5 = 0.8111: clean 0.8447, colour 0.808, blur
  0.817, both 0.774). The mean stayed between 0.80 and 0.81 over the last 10 epochs.
- **Threshold:** 0.31 (mean val F1 0.8137: clean 0.8472, colour 0.8109, blur 0.8185, both 0.7782).
- **INT8 static:** 2.08 MB. Its threshold by the same rule is 0.29 (mean val F1 0.8130).

**Test, scored once** (PyTorch, F1 / IoU / precision / recall):

| Model | Threshold (val) | Clean | Colour | Blur | Both |
|---|---|---|---|---|---|
| Siamese U-Net (Phase 1) | 0.45 | **0.8660** / 0.7636 / 0.8774 / 0.8548 | 0.6578 / 0.4901 / 0.8548 / 0.5346 | 0.3672 / 0.2249 / 0.9247 / 0.2291 | 0.0083 / 0.0042 / 0.5355 / 0.0042 |
| SegFormer-B0 (Phase 2) | 0.42 | 0.8573 / 0.7502 / 0.8565 / 0.8581 | **0.8131** / 0.6850 / 0.8143 / 0.8118 | 0.7936 / 0.6578 / 0.8152 / 0.7730 | 0.5875 / 0.4160 / 0.7374 / 0.4883 |
| Robust U-Net | 0.31 | 0.8426 / 0.7280 / 0.8474 / 0.8378 | 0.8005 / 0.6673 / 0.7922 / 0.8089 | **0.8224** / 0.6984 / 0.8263 / 0.8186 | **0.7862** / 0.6477 / 0.8047 / 0.7685 |

INT8 static, clean test, scored once: **0.8423** (IoU 0.7276; Phase 1 U-Net INT8: 0.8662).

**What it shows:**
- **The trade:** the robust U-Net gives up 0.023 clean test F1 (0.8660 → 0.8426). In return, "both" goes from
  0.0083 to 0.7862, which is 0.20 above SegFormer.
- **Colour:** it is slightly below SegFormer (0.8005 vs 0.8131). The augmentation has no histogram matching, and
  this column tests exactly that.
- **Blur:** it beats SegFormer (0.8224 vs 0.7936). But a Gaussian blur at σ = 1.5 lies inside the training
  augmentation, so this column is partly in-distribution for it (section 2).
- **Histogram matching (step 1):** it is opt-in, not the default. On the Phase 1 U-Net it moved clean val F1 from
  0.8721 to 0.8054, a change of 0.0667, far over the 0.002 limit (`exports/robustness/histmatch_val.json`).

## 6. Results on NAIP, with the OSM precision proxy (added after training)

All three models are INT8 static at their own val-selected thresholds (U-Net 0.42, robust U-Net 0.29, SegFormer
0.27). They were run on the three NAIP demo areas, without and with `--match-histogram`. Nothing was tuned on
these images. There are no labels, so none of this is a score.

- **Off OSM:** the share of polygons that touch no current OSM building (2 m buffer, Overpass snapshot of
  2026-12-20; section 4).
- **On 2018 OSM:** polygons touching a building that was already in OSM at the before date. These are likely
  alarms on unchanged buildings. The column means something only where OSM was mapped in 2018: Manor had 186
  buildings then, Hutto 0 and Princeton 2.

| Area | Model | Polygons | Off OSM | On 2018 OSM | Median area | Polygons, matched | Off OSM, matched | On 2018 OSM, matched |
|---|---|---|---|---|---|---|---|---|
| Hutto | U-Net (Phase 1) | 0 | — | 0 | — | 170 | 1.2% | 0 |
| Hutto | Robust U-Net | 332 | 0.6% | 0 | 300 m² | 399 | 0.3% | 0 |
| Hutto | SegFormer-B0 | 148 | 0.0% | 0 | 575 m² | 147 | 0.7% | 0 |
| Manor | U-Net (Phase 1) | 5 | 0.0% | 5 | 151 m² | 32 | 6.2% | 8 |
| Manor | Robust U-Net | 66 | 6.1% | 3 | 394 m² | 92 | 7.6% | 3 |
| Manor | SegFormer-B0 | 18 | 16.7% | 2 | 660 m² | 29 | 13.8% | 2 |
| Princeton | U-Net (Phase 1) | 0 | — | 0 | — | 97 | 1.0% | 0 |
| Princeton | Robust U-Net | 416 | 0.5% | 0 | 296 m² | 428 | 0.7% | 0 |
| Princeton | SegFormer-B0 | 227 | 0.0% | 0 | 518 m² | 246 | 0.4% | 0 |

The OSM buildings now: Hutto 794, Manor 325, Princeton 698.

**Reading the proxy:**
- In Hutto and Princeton almost every polygon of every model touches an OSM building, because both areas are now
  mapped densely. The proxy says the models are not marking empty land. It cannot tell a good outline from a bad
  one, nor a found house from a missed one.
- In Manor it separates more. All 5 of the Phase 1 U-Net's plain polygons touch buildings already mapped in 2018:
  these are the false alarms on old houses that the [NAIP demo](demo/README.md) describes.

![Princeton: each model, without (top) and with (bottom) histogram matching](robustness/naip_princeton_tx.jpg)

![Hutto](robustness/naip_hutto_tx.jpg)

![Manor](robustness/naip_manor_tx.jpg)

Close-up of Princeton at full resolution, 350 m × 350 m: the robust U-Net (left) and SegFormer (right).

![Princeton close-up: robust U-Net vs SegFormer](robustness/princeton_zoom.jpg)

**What the robust U-Net finds, by eye:**
- **Princeton and Hutto:** it covers the same rows of new houses as SegFormer, with no extra polygons on cleared
  lots, roads or the big-box store. Where SegFormer merges neighbours into row segments, it usually draws one
  outline per house: the median polygon is about 300 m², against 520–575 m² for SegFormer, and a house is about
  200 m². Like SegFormer, it still misses many dark-roofed houses, and the Hutto rows that were still under
  construction in June 2022.
- **Manor:** it marks most of the new apartment block in the north and parts of the new school in the north-west.
  Both were fields in 2018. SegFormer marked only a few small pieces of these, and the Phase 1 U-Net almost
  nothing. Three of its polygons touch buildings already mapped in 2018. Its 4 polygons off OSM are small
  (68–435 m²), and one of them is on the new school.
- **Histogram matching on the robust U-Net:** it adds 12–67 polygons, and the median polygon gets smaller
  (300 → 293, 394 → 269, 296 → 285 m²). Total area stays within 1%. The robust model does not need the option.
- **Phase 1 U-Net with matching:** it reaches 97–170 polygons, still well under the robust U-Net's 332–416, and
  they are scattered single houses.

**Not shown:**
- **Recall and precision on NAIP:** there are no labels.
- **How it does elsewhere:** the robust U-Net was not checked on any area other than these three.
- **The cost on LEVIR-like imagery:** 0.023 clean F1, as above. A user with LEVIR-like imagery would still pick
  the Phase 1 U-Net.

## Reproduce

```bash
uv run python scripts/robustness.py histmatch-val                     # step 1 rule
uv run python scripts/robustness.py build                             # data/LEVIR-CD-degraded/{colour,blur,both}
uv run python scripts/robustness.py score --checkpoint runs/siamese_unet/best.pt --kinds colour blur both
uv run python scripts/robustness.py score --checkpoint runs/segformer_b0/best.pt --kinds colour blur both
# robust U-Net: train (command in section 2), then
uv run python -m bcd.select_threshold --checkpoint runs/siamese_unet_robust/best.pt \
    --data data/LEVIR-CD data/LEVIR-CD-degraded/colour data/LEVIR-CD-degraded/blur data/LEVIR-CD-degraded/both
uv run python scripts/robustness.py score --checkpoint runs/siamese_unet_robust/best.pt --kinds clean colour blur both
uv run python -m bcd.onnx_export --checkpoint runs/siamese_unet_robust/best.pt --out exports/siamese_unet_robust/fp32
uv run python -m bcd.quantize --fp32 exports/siamese_unet_robust/fp32 --mode static --out exports/siamese_unet_robust/int8_static
uv run python -m bcd.select_threshold --checkpoint exports/siamese_unet_robust/int8_static/model.onnx --device cpu \
    --no-mlflow --data data/LEVIR-CD data/LEVIR-CD-degraded/colour data/LEVIR-CD-degraded/blur data/LEVIR-CD-degraded/both
uv run python -m bcd.evaluate --checkpoint exports/siamese_unet_robust/int8_static/model.onnx --device cpu \
    --no-mlflow --out exports/siamese_unet_robust/int8_static/eval_test.json
uv run python scripts/robustness.py table                             # section 5 table
uv run python scripts/naip_compare.py run                             # section 6 (needs scripts/osm_check.py fetch)
uv run python scripts/naip_compare.py figures
uv run python scripts/naip_compare.py hero                            # README image and close-up
```

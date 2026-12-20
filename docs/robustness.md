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

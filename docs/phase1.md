# Phase 1: Siamese U-Net baseline

[README](../README.md) · [Phase 1](phase1.md) · [Phase 2](phase2.md) · [Phase 3](phase3.md) · [Phase 4](phase4.md) · [GeoTIFF input](geotiff.md) · [NAIP demo](demo/README.md) · [Data and license](data-and-license.md)

## Results (Phase 1)

Official LEVIR-CD test split: 128 image pairs (1024×1024), scored as 2,048 non-overlapping 256×256 tiles, so every
test pixel counts once. Metrics are for the "change" class, accumulated over all test pixels. The checkpoint was
chosen by validation F1 and the decision threshold was chosen on the validation split only; the test split was
used once, for the numbers below.

| Model | Params | Best epoch | Threshold (val) | Val F1 | Test F1 | Test IoU | Test precision | Test recall |
|---|---|---|---|---|---|---|---|---|
| Siamese U-Net (FC-Siam-diff style) | 1.94M | 40/40 | 0.45 | 0.8720 | **0.8660** | 0.7636 | 0.8774 | 0.8548 |

Training: 40 epochs × 7,120 random 256×256 crops, batch 16, AdamW (lr 1e-3, weight decay 1e-4, one-cycle schedule),
BCE + Dice loss, seed 42, on an Apple M4 (PyTorch MPS backend). Training time: 10,818 s (about 3.0 h) excluding
per-epoch validation. Per-epoch validation metrics are in `runs/siamese_unet/metrics.jsonl` after a run.

Notes:
- The threshold sweep moved F1 very little (val F1 0.8718 at 0.50 vs 0.8720 at 0.45).
- Validation F1 was still creeping up at epoch 40 (0.8712 → 0.8718 over the last five epochs), so a longer
  schedule might help a little; not tested.
- MPS kernels are not bitwise deterministic, so a rerun with the same seed can differ slightly.

### Sanity check: overfitting a few batches

Before the full run, the model was trained on 16 fixed training tiles (2 batches of 8, no augmentation) for 1,000
steps: the loss fell to 0.019, and F1 on those same tiles, scored in eval mode, was 0.950 (IoU 0.904).

This check found a real bug. The first version ran the shared encoder on the before and after images in two
separate calls, so BatchNorm normalized each date with its own batch statistics in training but with shared
running statistics in eval. The loss still reached ~0.01 (0.012 at step 1,000), yet eval-mode F1 on the same tiles
was only 0.580 (IoU 0.408). Running both dates through the encoder as one batch fixed it. The bug can be re-created
with `--separate-dates` (result in `runs/overfit_check_bug.json`).

## How it works (data, model, training, threshold, metrics)

- **Data** (`src/bcd/data.py`): training samples random 256×256 crops from the 1024×1024 pairs. Rotations and
  flips are applied identically to both images and the mask; brightness/contrast jitter is drawn independently
  for each date, since the two acquisitions have different lighting. Evaluation tiles each image without overlap.
  Decoded images are cached as uint8 memmaps so data loading keeps up with the GPU.
- **Model** (`src/bcd/models/siamese_unet.py`): a U-Net encoder with shared weights processes both dates; at every
  scale the decoder gets |features(before) − features(after)| as its skip connection (after Daudt et al., ICIP 2018,
  "Fully Convolutional Siamese Networks for Change Detection").
- **Training** (`src/bcd/train.py`): keeps the best checkpoint by validation F1 and a resumable `last.pt`
  (model, optimizer, scheduler); the shuffle order depends only on (seed, epoch), so a resumed run sees the same
  batches.
- **Threshold** (`src/bcd/select_threshold.py`): one pass over validation builds probability histograms for
  changed and unchanged pixels, which gives exact metrics for every threshold from 0.05 to 0.95; the F1-maximizing
  value is saved and used by `bcd.evaluate`.
- **Metrics** (`src/bcd/metrics.py`): IoU, F1, precision and recall of the change class over all pixels.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. Runs on Apple-silicon (MPS), CUDA or CPU.

```bash
uv sync
uv run python scripts/download_levircd.py --accept-terms     # ~2.5 GB into data/, MD5-checked
uv run pytest -q                                              # 95 tests (C++ tests need the Phase 3 build)
uv run python scripts/overfit_check.py --batches 2 --batch-size 8 --steps 1000
uv run python scripts/overfit_check.py --batches 2 --batch-size 8 --steps 1000 --separate-dates  # re-creates the bug

caffeinate -i uv run python -m bcd.train --model siamese_unet --epochs 40 --batch-size 16 --lr 1e-3 \
    --seed 42 --workers 6 --out runs/siamese_unet --resume    # resumable: rerun the same command after a stop
uv run python -m bcd.select_threshold --checkpoint runs/siamese_unet/best.pt   # validation split only
uv run python -m bcd.evaluate --checkpoint runs/siamese_unet/best.pt           # test split, val threshold
uv run python scripts/results_table.py runs/siamese_unet                       # the Phase 1 table
```

`caffeinate -i` (macOS) only keeps the machine awake during the run; drop it elsewhere.

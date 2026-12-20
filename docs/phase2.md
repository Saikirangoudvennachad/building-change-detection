# Phase 2: SegFormer vs U-Net, MLflow, CI

[README](../README.md) · [Phase 1](phase1.md) · [Phase 2](phase2.md) · [Phase 3](phase3.md) · [Phase 4](phase4.md) · [GeoTIFF input](geotiff.md) · [NAIP demo](demo/README.md) · [Data and license](data-and-license.md)

## Results (Phase 2): transformer vs U-Net

Same test protocol as Phase 1 (all 128 test pairs, every pixel scored once; checkpoint and threshold chosen on
validation only).

| Model | Encoder init | Params | Best epoch | Threshold (val) | Val F1 | Test F1 | Test IoU | Test precision | Test recall | Train time |
|---|---|---|---|---|---|---|---|---|---|---|
| Siamese U-Net | from scratch | 1.94M | 40/40 | 0.45 | 0.8720 | **0.8660** | 0.7636 | 0.8774 | 0.8548 | 3.00 h |
| SegFormer-B0 CD | ImageNet MiT-b0 | 3.71M | 34/40 | 0.42 | 0.8647 | **0.8573** | 0.7502 | 0.8565 | 0.8581 | 3.94 h |

**This is not a like-for-like comparison.** The two models differ in **pretraining** (the U-Net is trained from
scratch; the SegFormer encoder starts from ImageNet-1k weights) and in **size** (1.94M vs 3.71M parameters).
Neither model's learning rate was tuned for best accuracy (see below). On this setup the smaller, from-scratch
U-Net scores 0.009 test F1 higher. A paired bootstrap over the 128 test images (10,000 resamples, seed 42, pooled F1
per resample) gives a mean difference (U-Net minus SegFormer) of 0.0086, 95% interval [0.0036, 0.0133]; 0.14% of
resamples favour SegFormer. The interval covers variation across test images only: each model was trained once,
with one seed, so training-run variation is not included.

Train time is the sum of per-epoch training time (validation excluded) on an Apple M4.

**Model** (`src/bcd/models/segformer_cd.py`): a MiT-B0 hierarchical transformer encoder (overlapping patch
embeddings, efficient self-attention with spatial reduction, Mix-FFN; widths 32/64/160/256, two blocks per stage).
Both dates go through the shared encoder as one batch. Per stage, |features(before) − features(after)| is projected
to 256 channels, upsampled to 1/4 resolution, concatenated and fused by a light MLP decoder (after Xie et al.,
NeurIPS 2021, "SegFormer"). Encoder weights: `nvidia/mit-b0` on Hugging Face, pinned to commit `80983a4`; the
sha256 of the file is checked before loading (`src/bcd/pretrained.py`) and recorded in the run's `config.json`.

**Training:** identical to the U-Net (same splits, crops, augmentation, BCE + Dice loss, AdamW with weight decay
1e-4, one-cycle schedule, batch 16, 40 epochs, seed 42) except the peak learning rate, **1e-4** instead of 1e-3.

### Why the SegFormer learning rate differs, and why the encoder is pretrained

The first attempt trained SegFormer from scratch with the U-Net's settings (lr 1e-3). It **collapsed**: by epoch 2
it predicted no change anywhere (val F1 0.0000). Three-epoch probes at lower rates (val only) also collapsed or
failed. "Score gap" is the mean raw score (logit) on changed pixels minus that on unchanged pixels, in pooled
standard deviations, on 48 fixed validation tiles; the trained U-Net reaches 4.50.

| SegFormer probe (3 epochs) | Encoder | Val F1 (ep 1 / 2 / 3) | Score gap (pooled std) | Pixels > 0.5 | Result |
|---|---|---|---|---|---|
| lr 1e-3 | scratch | 0.028 / 0.000 / 0.000 | 0.61 (epoch 4) | 0 | collapsed |
| lr 2e-4 | scratch | 0.036 / 0.044 / 0.002 | 0.25 | 0 | collapsed |
| lr 1e-4 | scratch | 0.056 / 0.066 / 0.047 | 0.26 | 45,110 | failed |
| lr 6e-5 | scratch | 0.076 / 0.047 / 0.042 | 0.10 | 30,883 | failed |
| lr 1e-4 | ImageNet | 0.110 / 0.296 / **0.594** | **2.87** | 127,258 | learning |
| lr 6e-5 | ImageNet | 0.151 / 0.306 / **0.591** | **2.82** | 164,944 | learning |

Since three learning rates failed the same way, the rate was probably not the cause. Overfit checks on 16 tiles
(`scripts/overfit_check.py`, lr 1e-4, 1,000 steps), adding the full-run settings one at a time: from scratch,
SegFormer fits them with Adam (F1 0.943), and AdamW with weight decay, the no-decay split for norms and biases,
and the one-cycle schedule leave that unchanged (0.943, 0.943, 0.937). Augmentation lowers the fit to 0.778 and
mixing in empty tiles to 0.534, but with the batch layout held fixed the empty tiles cost far less (0.944 → 0.890,
score gap unchanged), and the U-Net fits every variant (F1 ≥ 0.999). None of these explains a collapse. A scale ladder
(`scripts/scale_ladder.py`, Adam lr 1e-4, 3,000 steps × batch 16 for every rung, no augmentation) then showed the
problem is generalization from scratch on this little data:

| Scale ladder rung | Train-crop F1 | Train gap | Val F1 (256 val tiles) | Val gap | Step train gap ≥ 3 |
|---|---|---|---|---|---|
| 16 crops, scratch | 0.941 | 3.78 | 0.012 | −0.24 | 200 |
| 128 crops, scratch | 0.901 | 3.97 | 0.004 | 0.37 | 600 |
| 1,024 crops, scratch | 0.783 | 3.23 | 0.132 | 1.27 | 2,300 |
| 1,024 crops, ImageNet encoder | 0.815 | 3.20 | **0.801** | **3.18** | 1,400 |

(F1 at 0.5; gaps in pooled std; values at the last step.) Training from scratch was a default, not a weighed
choice; with ~445 training images a from-scratch transformer encoder memorizes without generalizing, while the
pretrained encoder's validation scores track its training scores. The from-scratch rows above are kept as the
ablation; no 40-epoch from-scratch run was done.

**Learning-rate choice (pretrained):** 6e-5 and 1e-4 tied on the 3-epoch probe (val F1 0.591 vs 0.594). 1e-4 was
picked for its higher val precision (0.728 vs 0.616) and score gap (2.87 vs 2.82); the difference is within noise.
**The U-Net's learning rate (1e-3) was never tuned**; it was the first value used.

**Weight decay:** both models use AdamW with weight decay 1e-4 on every tensor. In float32, decoupled decay
multiplies each weight by 1 − lr × 1e-4, which rounds to exactly 1 when lr is below ≈ 2.985e-4. So for the
SegFormer (peak lr 1e-4) weight decay is a **no-op**; for the U-Net it is active only while its one-cycle rate is
above that value (63% of its steps).

### Experiment tracking (MLflow)

Every training run is one MLflow run: config as params (including git commit, command and encoder sha256),
per-epoch train loss / val metrics / learning rate, the val-selected threshold and final val metrics, test
metrics, score-gap checks, and small JSON result files. Probe runs are tagged `probe`. **Model weights are never
logged.** A stopped run (Ctrl-C, SIGTERM, SIGHUP) is closed as KILLED.

The store is a local SQLite file, `mlruns/mlflow.db` (gitignored), not MLflow's plain-folder store, which MLflow 3.x
refuses by default. Browse with `uv run mlflow ui --backend-store-uri sqlite:///mlruns/mlflow.db`.

### CI

`.github/workflows/ci.yml` runs `uv sync --locked`, `ruff check`, builds the C++ program against the pinned
ONNX Runtime linux-x64 tarball (sha256-checked), runs `pytest` on Ubuntu (CPU-only torch), then builds the
service image and smoke-tests the container with a random-weight model. The tests (95 since the GeoTIFF step) use small synthetic images and GeoTIFFs,
a synthetic encoder checkpoint and random-weight models, so CI needs neither the dataset nor any weights. They include SegFormer output shape, the BatchNorm / shared-encoder train-vs-eval check, exact
resume, MLflow logging, pretrained-weight loading with the sha256 check, ONNX export parity with PyTorch for both
models, dynamic and static INT8 quantization, and a C++ smoke test (random-weight export, generated image pair,
mask compared with Python ONNX Runtime), the polygon code (known shapes, holes, touching buildings, exact
trace/rasterise round trip, repair, GeoJSON transform and winding), and the web API (happy path, every validation
error, not-ready, metrics and the confidence-log format), and the GeoTIFF path (map coordinates of a drawn square,
areas, every pair error, padding and block-size invariance, the CLI and the service).

## Reproduce

Setup, data download and the U-Net run are in [Phase 1](phase1.md#reproduce).

SegFormer (Phase 2). The ImageNet encoder weights are downloaded separately (see [Data and license](data-and-license.md)):

```bash
mkdir -p data/pretrained/mit-b0
curl -sSfL -o data/pretrained/mit-b0/pytorch_model.bin \
  https://huggingface.co/nvidia/mit-b0/resolve/80983a413c30d36a39c20203974ae7807835e2b4/pytorch_model.bin

caffeinate -i uv run python -m bcd.train --model segformer_b0 \
    --pretrained-encoder data/pretrained/mit-b0/pytorch_model.bin --epochs 40 --batch-size 16 --lr 1e-4 \
    --seed 42 --workers 6 --out runs/segformer_b0 --resume
uv run python -m bcd.select_threshold --checkpoint runs/segformer_b0/best.pt
uv run python -m bcd.evaluate --checkpoint runs/segformer_b0/best.pt
uv run python scripts/results_table.py runs/siamese_unet runs/segformer_b0     # the Phase 2 table

# paired bootstrap of the test F1 difference (per-image counts at the val-selected thresholds 0.45 / 0.42)
uv run python -m bcd.evaluate --checkpoint runs/siamese_unet/best.pt --per-image --no-mlflow \
    --out runs/siamese_unet/eval_test_per_image.json
uv run python -m bcd.evaluate --checkpoint runs/segformer_b0/best.pt --per-image --no-mlflow \
    --out runs/segformer_b0/eval_test_per_image.json
uv run python scripts/paired_bootstrap.py runs/siamese_unet/eval_test_per_image.json \
    runs/segformer_b0/eval_test_per_image.json --out runs/bootstrap_unet_vs_segformer.json

# learning-rate probes (3 epochs of the 40-epoch schedule) and the collapse check
uv run python -m bcd.train --model segformer_b0 --pretrained-encoder data/pretrained/mit-b0/pytorch_model.bin \
    --epochs 40 --stop-after 3 --batch-size 16 --lr 1e-4 --seed 42 --workers 6 \
    --out runs/probes/segformer_b0_pre_lr1e-4 --tag probe --tag lr=1e-4 --tag encoder=imagenet-mit-b0
uv run python scripts/score_gap.py runs/probes/segformer_b0_pre_lr1e-4/last.pt
# from-scratch probes: drop --pretrained-encoder (lr 1e-3, 2e-4, 1e-4, 6e-5)

# scale ladder (one rung per line in the table; --crops 16 / 128 / 1024)
uv run python scripts/scale_ladder.py --steps 3000 --batch-size 16 --lr 1e-4 --seed 42 --crops 1024 \
    --out runs/scale_ladder/scratch_1024.json
uv run python scripts/scale_ladder.py --steps 3000 --batch-size 16 --lr 1e-4 --seed 42 --crops 1024 \
    --pretrained-encoder data/pretrained/mit-b0/pytorch_model.bin --out runs/scale_ladder/pretrained_1024.json
```

`caffeinate -i` (macOS) only keeps the machine awake during the run; drop it elsewhere.

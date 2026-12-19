# Building Change Detection (LEVIR-CD)

Input: two satellite images of the same place taken at different times.
Output: a per-pixel mask of where buildings appeared or disappeared.
(Polygon/GeoJSON output is added in a later phase.)

Status: **Phase 3** — ONNX export, INT8 quantization, a C++ inference program (ONNX Runtime) and CPU/GPU speed
measurements, on top of the Phase 1 Siamese U-Net and the Phase 2 SegFormer-style transformer, with MLflow
experiment tracking and CI (ruff, pytest on synthetic data, C++ build and smoke test).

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
ONNX Runtime linux-x64 tarball (sha256-checked), and runs `pytest` on Ubuntu (CPU-only torch). The 57 tests use
small synthetic images, a synthetic encoder checkpoint and random-weight models, so CI needs neither the dataset
nor any weights. They include SegFormer output shape, the BatchNorm / shared-encoder train-vs-eval check, exact
resume, MLflow logging, pretrained-weight loading with the sha256 check, ONNX export parity with PyTorch for both
models, dynamic and static INT8 quantization, and a C++ smoke test (random-weight export, generated image pair,
mask compared with Python ONNX Runtime).

## Results (Phase 3): ONNX export, INT8 quantization, C++ inference, speed and size

Both trained models are exported to ONNX, quantized to INT8 with ONNX Runtime, and run from a small C++ program.
Every number below comes from a real run; the commands are under "Reproduce". **No exported or quantized model is
published** (see "Data and license").

### ONNX export

- Exporter: `torch.onnx.export(..., dynamo=True)`, **opset 18** (onnx 1.24.0, onnxscript 0.7.2,
  onnxruntime 1.32.0). Inputs `before` and `after`, `[N, 3, 256, 256]` float32, already ImageNet-normalised;
  output `logits`, `[N, 256, 256]`.
- **Shape: dynamic batch, fixed 256×256 tiles.** Training, threshold selection and evaluation all work on
  256×256 tiles, so a fixed tile size matches the models as validated and lets ONNX Runtime plan static spatial
  shapes. The batch stays dynamic so one call can take all 16 tiles of a 1024×1024 pair, or a single tile.
- Parity with PyTorch on a fixed set of 48 val tiles (seed-0 permutation, the same set as the score-gap check):

| Model | ONNX file | Max abs logit diff | Mean abs logit diff | Test counts through ONNX Runtime (Python, CPU) vs PyTorch |
|---|---|---|---|---|
| U-Net | 7.87 MB | 3.2e-4 | 4.7e-6 | tp/fp/fn/tn identical; F1 0.8660, IoU 0.7636 |
| SegFormer | 15.75 MB | 2.4e-4 | 9.2e-6 | 1 pixel of 134,217,728 moves from tn to fp; F1 0.8573, IoU 0.7502 |

### INT8 quantization

ONNX Runtime quantization after `quant_pre_process`. **Dynamic**: INT8 weights, activations quantized at run time.
**Static**: QDQ format, per-channel INT8 weights, UINT8 activations, MinMax calibration on **256 train tiles**
(eval-mode tiling, no augmentation, chosen with `torch.randperm`, seed 42; the tile ids are recorded in each
model's `export.json`). No val or test data is used for calibration. Each quantized model gets its own threshold,
selected on val, and is then scored on test once.

| Model | Variant | File | Threshold (val) | Val F1 | Test F1 | Test IoU | Precision | Recall | Test ΔF1 vs FP32 |
|---|---|---|---|---|---|---|---|---|---|
| U-Net | FP32 | 7.87 MB | 0.45 | 0.8720 | 0.8660 | 0.7636 | 0.8774 | 0.8548 | — |
| U-Net | INT8 dynamic | 2.55 MB | 0.44 | 0.8719 | 0.8659 | 0.7635 | 0.8768 | 0.8553 | −0.0001 |
| U-Net | INT8 static | 2.08 MB | 0.42 | 0.8721 | 0.8662 | 0.7639 | 0.8750 | 0.8575 | +0.0002 |
| SegFormer | FP32 | 15.75 MB | 0.42 | 0.8647 | 0.8573 | 0.7502 | 0.8565 | 0.8581 | — |
| SegFormer | INT8 dynamic | 3.90 MB | 0.42 | 0.8634 | 0.8560 | 0.7483 | 0.8587 | 0.8534 | −0.0012 |
| SegFormer | INT8 static | 4.16 MB | 0.27 | 0.8597 | 0.8523 | 0.7426 | 0.8550 | 0.8495 | −0.0050 |

- No variant loses more than 0.01 test F1.
- **SegFormer static INT8's val-selected threshold moved from 0.42 (FP32) to 0.27.** The threshold was
  re-selected on val as for every variant; the test score uses 0.27. It is also the variant with the largest
  val F1 drop (−0.0050).
- Choosing by val F1 and file size only (not by test): for the **U-Net, static INT8** keeps val F1
  (0.8721 vs 0.8720) at 26% of the FP32 file size. For **SegFormer**, both INT8 variants lose val F1
  (−0.0013 dynamic, −0.0050 static); dynamic INT8 is the smaller loss at 25% of the size.

### C++ program

`cpp/` is a CMake project, `bcd_infer`, using the ONNX Runtime C++ API (CPU). It reads a before/after PNG pair and
a model, and writes the mask PNG (255 = change). It uses the same steps as the Python evaluation: non-overlapping
256×256 tiles in row-major order (one batch per pair), `(pixel/255 − mean)/std` with ImageNet mean/std,
`sigmoid`, and the binned decision rule `floor(p·1000) ≥ round(threshold·1000)`. The threshold is read from the
top-level `threshold` key of the model's `threshold.json`; it is never hard-coded.

- ONNX Runtime: the official **1.32.0** release tarball (MIT license). CMake downloads it into `third_party/`
  (gitignored) and checks its sha256 (pinned for osx-arm64 and linux-x64); `-DONNXRUNTIME_ROOT=...` uses an
  existing copy instead.
- Image IO: [stb](https://github.com/nothings/stb) `stb_image.h` / `stb_image_write.h` by Sean Barrett, vendored
  unmodified at commit `2186693` in `cpp/vendor/stb/` (public domain or MIT; license and hashes there).
- CMake itself comes from the `cmake` PyPI wheel (4.5.1), a dev dependency, so nothing is installed system-wide.

```bash
uv run cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
uv run cmake --build cpp/build -j
cpp/build/bcd_infer --model exports/siamese_unet/int8_static/model.onnx \
    --before data/LEVIR-CD/test/A/test_1.png --after data/LEVIR-CD/test/B/test_1.png --out mask.png
# options: --threshold-json PATH (default: threshold.json next to the model), --threads N,
#          --bench RUNS --warmup W (prints raw timings as JSON)
```

**Parity on all 128 test pairs** (C++ masks vs the Python ONNX Runtime masks, every model at its own
`threshold.json`):

| Model | Variant | Threshold | Pixels that differ | C++ tp / fp / fn | C++ test F1 | C++ test IoU |
|---|---|---|---|---|---|---|
| U-Net | FP32 | 0.45 | 0 of 134,217,728 | 5,844,426 / 816,311 / 992,978 | 0.8660 | 0.7636 |
| U-Net | INT8 dynamic | 0.44 | 0 | 5,847,780 / 821,497 / 989,624 | 0.8659 | 0.7635 |
| U-Net | INT8 static | 0.42 | 0 | 5,862,998 / 837,336 / 974,406 | 0.8662 | 0.7639 |
| SegFormer | FP32 | 0.42 | 0 | 5,866,863 / 983,229 / 970,541 | 0.8573 | 0.7502 |
| SegFormer | INT8 dynamic | 0.42 | 0 | 5,834,808 / 959,968 / 1,002,596 | 0.8560 | 0.7483 |
| SegFormer | INT8 static | 0.27 | 0 | 5,808,708 / 984,856 / 1,028,696 | 0.8523 | 0.7426 |

For every model the C++ pooled counts equal the Python ONNX Runtime counts, which equal that model's test
evaluation (`eval_test.json`).

### Speed and size

**Method** (`scripts/benchmark.py`):
- Hardware: Apple M4 (4 performance + 6 efficiency cores), 24 GB, macOS 26.7.3. PyTorch 2.15.0,
  ONNX Runtime 1.32.0.
- Power: `pmset -g batt` reported "Now drawing from 'AC Power'" at the start and at the end of the run. The script
  refuses to run otherwise.
- Input: test pair `test_1`, normalised once. **Tile** = forward pass on one 256×256 tile (batch 1);
  **pair** = forward pass on all 16 tiles of the 1024×1024 pair as one batch. Times exclude PNG decode and
  preprocessing, except the **C++ end-to-end** column: the whole program path (decode both PNGs, preprocess,
  forward, threshold, encode the mask PNG) for one pair.
- Each configuration runs in a fresh process: 10 warm-up runs, then **50 timed runs**; median and p90 reported.
  MPS timings include `torch.mps.synchronize()` after each forward.
- Threads: the same intra-op thread count for PyTorch CPU and ONNX Runtime, measured at **4** (the performance
  cores) and **10** (all cores). 4 threads is as fast or faster in every configuration.
- Background load: no other heavy job was running, but macOS's own background services were. A sampler recorded
  the summed CPU use of all other processes every 5 s (429 samples over the run): median 36%, p90 132%,
  max 458% of one core. The medians are less affected by this than the p90 values.
- Peak memory: the process's peak resident set size (`getrusage`). It includes the interpreter and runtime
  libraries, so it compares processes, not models. The C++ process also runs the end-to-end loop, so its peak
  is not directly comparable to the Python ONNX Runtime process (the C++ peak is higher, which I have not
  broken down further). **Peak memory is not reported for MPS**, because GPU allocations are not part of RSS.
- File size: the `.onnx` file for ONNX Runtime; the PyTorch rows show the `best.pt` checkpoint.

**4 threads** (MPS rows run on the GPU):

| Model | Variant | Backend | File | Tile median / p90 (ms) | Pair median / p90 (ms) | C++ end-to-end pair median / p90 (ms) | Peak RSS |
|---|---|---|---|---|---|---|---|
| U-Net | FP32 | PyTorch MPS | 7.82 MB | 6.6 / 6.7 | 104 / 106 | — | not measured |
| U-Net | FP32 | PyTorch CPU | 7.82 MB | 31.1 / 34.2 | 737 / 788 | — | 1074 MiB |
| U-Net | FP32 | ORT Python CPU | 7.87 MB | 39.6 / 41.1 | 513 / 547 | — | 507 MiB |
| U-Net | FP32 | ORT C++ CPU | 7.87 MB | 41.1 / 41.8 | 533 / 553 | 585 / 665 | 826 MiB |
| U-Net | INT8 dynamic | ORT Python CPU | 2.55 MB | 23.4 / 24.2 | 419 / 439 | — | 499 MiB |
| U-Net | INT8 dynamic | ORT C++ CPU | 2.55 MB | 26.1 / 32.7 | 448 / 465 | 518 / 566 | 855 MiB |
| U-Net | INT8 static | ORT Python CPU | 2.08 MB | 16.8 / 18.7 | 275 / 313 | — | 433 MiB |
| U-Net | INT8 static | ORT C++ CPU | 2.08 MB | 17.3 / 18.0 | 286 / 320 | 317 / 331 | 698 MiB |
| SegFormer | FP32 | PyTorch MPS | 14.93 MB | 8.1 / 8.8 | 211 / 240 | — | not measured |
| SegFormer | FP32 | PyTorch CPU | 14.93 MB | 172.8 / 187.8 | 2407 / 2499 | — | 1337 MiB |
| SegFormer | FP32 | ORT Python CPU | 15.75 MB | 26.7 / 27.6 | 590 / 649 | — | 1012 MiB |
| SegFormer | FP32 | ORT C++ CPU | 15.75 MB | 27.4 / 28.0 | 595 / 682 | 642 / 701 | 1628 MiB |
| SegFormer | INT8 dynamic | ORT Python CPU | 3.90 MB | 45.3 / 49.1 | 739 / 815 | — | 943 MiB |
| SegFormer | INT8 dynamic | ORT C++ CPU | 3.90 MB | 47.2 / 48.9 | 733 / 813 | 768 / 808 | 1556 MiB |
| SegFormer | INT8 static | ORT Python CPU | 4.16 MB | 30.7 / 31.6 | 489 / 525 | — | 566 MiB |
| SegFormer | INT8 static | ORT C++ CPU | 4.16 MB | 30.1 / 30.8 | 486 / 500 | 518 / 551 | 855 MiB |

**10 threads, CPU rows** (same run):

| Model | Variant | Backend | Tile median / p90 (ms) | Pair median / p90 (ms) | C++ end-to-end pair median / p90 (ms) |
|---|---|---|---|---|---|
| U-Net | FP32 | PyTorch CPU | 31.6 / 35.4 | 1483 / 1552 | — |
| U-Net | FP32 | ORT Python CPU | 83.6 / 91.5 | 580 / 645 | — |
| U-Net | FP32 | ORT C++ CPU | 81.7 / 88.1 | 564 / 619 | 606 / 667 |
| U-Net | INT8 dynamic | ORT Python CPU | 33.0 / 61.5 | 566 / 703 | — |
| U-Net | INT8 dynamic | ORT C++ CPU | 45.1 / 58.3 | 593 / 693 | 697 / 926 |
| U-Net | INT8 static | ORT Python CPU | 20.9 / 33.5 | 379 / 498 | — |
| U-Net | INT8 static | ORT C++ CPU | 20.0 / 30.6 | 290 / 375 | 369 / 494 |
| SegFormer | FP32 | PyTorch CPU | 318.1 / 331.2 | 7463 / 7751 | — |
| SegFormer | FP32 | ORT Python CPU | 39.6 / 46.0 | 730 / 911 | — |
| SegFormer | FP32 | ORT C++ CPU | 41.3 / 54.2 | 686 / 866 | 733 / 946 |
| SegFormer | INT8 dynamic | ORT Python CPU | 60.9 / 76.0 | 936 / 1084 | — |
| SegFormer | INT8 dynamic | ORT C++ CPU | 64.1 / 89.3 | 923 / 1147 | 976 / 1164 |
| SegFormer | INT8 static | ORT Python CPU | 41.6 / 76.7 | 590 / 677 | — |
| SegFormer | INT8 static | ORT C++ CPU | 52.4 / 92.3 | 616 / 697 | 679 / 788 |

What the measurements show (4 threads, medians, per 1024×1024 pair):
- **ONNX Runtime vs PyTorch on CPU**: U-Net FP32 513 ms vs 737 ms; SegFormer FP32 590 ms vs 2,407 ms.
- **INT8 static** is the fastest CPU variant for both models: U-Net 275 ms (FP32 513 ms), SegFormer 489 ms
  (FP32 590 ms).
- **SegFormer dynamic INT8 is slower than its FP32 export** (739 vs 590 ms per pair, 45 vs 27 ms per tile).
  A likely cause, not measured here, is the cost of quantizing activations at run time.
- **C++ vs Python ONNX Runtime**: within 7% on the forward pass (C++ is the slower one for the U-Net). Both call the same runtime, so the
  C++ program is about deployment (no Python), not speed. The full C++ path adds 31–70 ms per pair for PNG
  decode/encode and pre/post-processing.
- **PyTorch on the M4 GPU (MPS)** is fastest overall: U-Net 104 ms, SegFormer 211 ms per pair.
- **4 vs 10 threads**: 4 threads is as fast or faster everywhere; adding the efficiency cores slows
  parallel work down.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. Runs on Apple-silicon (MPS), CUDA or CPU.

```bash
uv sync
uv run python scripts/download_levircd.py --accept-terms     # ~2.5 GB into data/, MD5-checked
uv run pytest -q                                              # 57 tests (C++ tests need the build below)
uv run python scripts/overfit_check.py --batches 2 --batch-size 8 --steps 1000
uv run python scripts/overfit_check.py --batches 2 --batch-size 8 --steps 1000 --separate-dates  # re-creates the bug

caffeinate -i uv run python -m bcd.train --model siamese_unet --epochs 40 --batch-size 16 --lr 1e-3 \
    --seed 42 --workers 6 --out runs/siamese_unet --resume    # resumable: rerun the same command after a stop
uv run python -m bcd.select_threshold --checkpoint runs/siamese_unet/best.pt   # validation split only
uv run python -m bcd.evaluate --checkpoint runs/siamese_unet/best.pt           # test split, val threshold
uv run python scripts/results_table.py runs/siamese_unet                       # the Phase 1 table
```

SegFormer (Phase 2). The ImageNet encoder weights are downloaded separately (see "Data and license"):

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

Phase 3 (export, quantization, C++, speed). `<m>` is `siamese_unet` or `segformer_b0`; outputs go to `exports/`
(gitignored):

```bash
# ONNX export (opset 18) with the val-tile parity check, then the test set through ONNX Runtime (Python, CPU)
uv run python -m bcd.onnx_export --checkpoint runs/<m>/best.pt --out exports/<m>/fp32
uv run python -m bcd.evaluate --checkpoint exports/<m>/fp32/model.onnx --device cpu --no-mlflow --per-image \
    --out exports/<m>/fp32/eval_test.json

# INT8: <mode> is dynamic or static (static calibrates on 256 train tiles, seed 42);
# threshold re-selected on val, then test scored once
uv run python -m bcd.quantize --fp32 exports/<m>/fp32 --mode <mode> --out exports/<m>/int8_<mode>
uv run python -m bcd.select_threshold --checkpoint exports/<m>/int8_<mode>/model.onnx --device cpu --no-mlflow
uv run python -m bcd.evaluate --checkpoint exports/<m>/int8_<mode>/model.onnx --device cpu --no-mlflow \
    --per-image --out exports/<m>/int8_<mode>/eval_test.json

# C++ program and its parity with Python ONNX Runtime on the 128 test pairs (<v>: fp32, int8_dynamic, int8_static)
uv run cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && uv run cmake --build cpp/build -j
uv run python scripts/cpp_parity.py exports/<m>/<v>

# speed and size (plugged in; refuses to run on battery), then the tables above
caffeinate -i uv run python scripts/benchmark.py --threads 4 10 --out exports/benchmark.json
uv run python scripts/benchmark.py --table exports/benchmark.json
```

`caffeinate -i` (macOS) only keeps the machine awake during the run; drop it elsewhere.

## How it works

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

## Data and license

This project uses **LEVIR-CD** by Hao Chen and Zhenwei Shi (LEVIR lab, Beihang University):
637 bitemporal Google Earth image pairs (1024×1024, 0.5 m/pixel) from Texas, USA, with expert building-change
labels, split 445 / 64 / 128 into train / val / test.

The authors' terms (https://justchenhao.github.io/LEVIR/): *"All images and annotations in LEVIR-CD can only be
used for academic purposes, but are prohibited for any commercial use."* Use of the Google Earth images must also
respect the [Google Earth terms of use](https://www.google.com/permissions/geoguidelines/).

The download script fetches the dataset from the Hugging Face mirror used by
[TorchGeo](https://github.com/microsoft/torchgeo)'s `LEVIRCD` loader, pinned to the same commit and verified
with the same MD5 checksums. It requires `--accept-terms`.

The SegFormer encoder starts from **MiT-b0 ImageNet weights** by NVIDIA
([huggingface.co/nvidia/mit-b0](https://huggingface.co/nvidia/mit-b0), commit `80983a4`, 14.4 MB), released under
the [NVIDIA Source Code License for SegFormer](https://github.com/NVlabs/SegFormer/blob/master/LICENSE). That
license allows **non-commercial use only** ("research or evaluation purposes only"), and the limit extends to
derivative works, which includes any model fine-tuned from these weights.

**What this repository contains:** code, measured results and the commands to reproduce them. It does **not**
contain the dataset, the pretrained encoder weights or any trained weights, and no weights, pretrained or
trained, are published anywhere (not in this repo, releases, or Hugging Face). **That includes the exported ONNX
models and the INT8 quantized models**: they are derived from the trained weights and stay local (`exports/` is
gitignored). Train and export your own with the commands above.

Third-party code: ONNX Runtime (MIT, downloaded at build time, not committed) and stb (public domain / MIT,
vendored in `cpp/vendor/stb/`).

Citation:

```bibtex
@Article{Chen2020,
  AUTHOR = {Chen, Hao and Shi, Zhenwei},
  TITLE = {A Spatial-Temporal Attention-Based Method and a New Dataset for Remote Sensing Image Change Detection},
  JOURNAL = {Remote Sensing},
  VOLUME = {12},
  YEAR = {2020},
  NUMBER = {10},
  ARTICLE-NUMBER = {1662},
  DOI = {10.3390/rs12101662}
}
```

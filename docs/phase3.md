# Phase 3: ONNX export, INT8 quantization, C++ inference, speed and size

[README](../README.md) · [Phase 1](phase1.md) · [Phase 2](phase2.md) · [Phase 3](phase3.md) · [Phase 4](phase4.md) · [GeoTIFF input](geotiff.md) · [NAIP demo](demo/README.md) · [Data and license](data-and-license.md)

## Results (Phase 3): ONNX export, INT8 quantization, C++ inference, speed and size

Both trained models are exported to ONNX, quantized to INT8 with ONNX Runtime, and run from a small C++ program.
Every number below comes from a real run; the commands are under [Reproduce](#reproduce). **No exported or quantized model is
published** (see [Data and license](data-and-license.md)).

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

Needs the trained checkpoints from [Phase 1](phase1.md#reproduce) and [Phase 2](phase2.md#reproduce).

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

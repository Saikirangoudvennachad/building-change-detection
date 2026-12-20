# Building change detection

[![CI](https://github.com/Saikirangoudvennachad/building-change-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/Saikirangoudvennachad/building-change-detection/actions/workflows/ci.yml)
[![License: MIT (code only)](https://img.shields.io/badge/license-MIT%20%28code%20only%29-blue.svg)](LICENSE)

Finds buildings that appeared between two aerial or satellite images of the same place, and returns them as map polygons.

![NAIP 2018, NAIP 2022, U-Net output, SegFormer output, Princeton TX](docs/demo/princeton_tx/before_after_detected.jpg)

*Princeton, Texas, 1 km². Left to right: NAIP 2018, NAIP 2022, the U-Net's polygons (none), SegFormer-B0's
polygons (227). On this imagery, which neither model was trained on, the U-Net misses the new houses and SegFormer
finds most of them; see the [NAIP demo](docs/demo/README.md). NAIP imagery: USDA, public domain.*

## What it does

You give it a "before" and an "after" image. It outputs:
- a change mask, which marks each pixel that became or stopped being part of a building;
- one cleaned polygon per changed building, as GeoJSON;
- for GeoTIFF input, polygons in longitude/latitude with each building's area in m².

The models are a Siamese U-Net and a SegFormer-B0, trained on the
[LEVIR-CD](https://justchenhao.github.io/LEVIR/) benchmark. They run on a CPU through ONNX Runtime (INT8),
from a command line, a C++ program, or a FastAPI service in Docker and local Kubernetes.

## Quick start

**No trained weights are included, so you train your own model first.** The training data (LEVIR-CD) may be
used for academic, non-commercial purposes only. Models trained on it carry the same limit, and so do the
NVIDIA MiT-b0 encoder weights that SegFormer starts from. Publishing weights would pass those limits on, so
this repository ships code only.

Requires [uv](https://docs.astral.sh/uv/) and Python 3.12. Training takes about 3 hours on an Apple M4 GPU.

```bash
uv sync
uv run python scripts/download_levircd.py --accept-terms         # LEVIR-CD, ~2.5 GB, MD5-checked; read its terms first

# 1. train the U-Net and pick its threshold on the validation split
caffeinate -i uv run python -m bcd.train --model siamese_unet --epochs 40 --batch-size 16 --lr 1e-3 \
    --seed 42 --workers 6 --out runs/siamese_unet --resume
uv run python -m bcd.select_threshold --checkpoint runs/siamese_unet/best.pt

# 2. export to ONNX, quantize to INT8, re-pick the threshold on validation
uv run python -m bcd.onnx_export --checkpoint runs/siamese_unet/best.pt --out exports/siamese_unet/fp32
uv run python -m bcd.quantize --fp32 exports/siamese_unet/fp32 --mode static --out exports/siamese_unet/int8_static
uv run python -m bcd.select_threshold --checkpoint exports/siamese_unet/int8_static/model.onnx --device cpu --no-mlflow

# 3. detect changes between your own GeoTIFFs (3-band RGB, uint8, same CRS and pixel grid, ideally 0.5 m)
uv run bcd detect before.tif after.tif -o changes.geojson --mask-out mask.tif
```

`changes.geojson` opens in [geojson.io](https://geojson.io) or QGIS. For a model that did better on the NAIP
demo imagery, train SegFormer-B0 too (see [Phase 2](docs/phase2.md#reproduce)) and pass `--model`.
Remove `caffeinate -i` when not on macOS.

## Results

These figures are on the LEVIR-CD test split, 128 image pairs of 1024 × 1024 pixels at 0.5 m. Every threshold
and setting was chosen on the validation split, and the test split was scored once per final setting.

| | Siamese U-Net | SegFormer-B0 |
|---|---|---|
| Parameters | 1.94 M | 3.71 M (ImageNet encoder) |
| Test F1 / IoU, PyTorch | **0.8660** / 0.7636 | 0.8573 / 0.7502 |
| ONNX file, FP32 → INT8 static | 7.87 → **2.08 MB** | 15.75 → 4.16 MB |
| Test F1, INT8 static | 0.8662 | 0.8523 |
| CPU time per 1024 × 1024 pair, INT8 static (M4, 4 threads, median) | **275 ms** | 489 ms |
| Building-level F1 at IoU ≥ 0.5: raw mask → cleaned polygons (INT8 static) | 0.695 → **0.776** | — |

- **U-Net vs SegFormer:** the U-Net's lead in test F1 is 0.0086. Its paired-bootstrap 95% interval is
  [0.0036, 0.0133].
- **Polygon cleanup:** it costs 0.0044 pixel F1 and brings the median outline from 94 vertices to 11 per
  building. All six quantized variants are compared in [Phase 3](docs/phase3.md).
- **Service:** the Docker/Kubernetes service returned the same masks as the C++ program on all 128 test pairs.
  It dropped 0 of 143 requests during 3 rolling restarts and served 2.4 pairs/s on a 4-vCPU VM
  ([Phase 4](docs/phase4.md)).
- **New imagery:** on the [NAIP demo](docs/demo/README.md), with no ground truth and so no score, the U-Net found
  almost nothing, and SegFormer found most new houses but merged neighbouring ones.

## Details

| Page | Contents |
|---|---|
| [Phase 1](docs/phase1.md) | Siamese U-Net: training, threshold, test results, the overfitting check that found a BatchNorm bug, how the pipeline works |
| [Phase 2](docs/phase2.md) | SegFormer-B0 vs U-Net, why the encoder is pretrained, paired bootstrap, MLflow, CI |
| [Phase 3](docs/phase3.md) | ONNX export, INT8 quantization (all six variants), the C++ program, speed and size |
| [Phase 4](docs/phase4.md) | Building polygons, the web API, confidence logging for drift, Docker, kind, the rolling update and load test |
| [GeoTIFF input](docs/geotiff.md) | `bcd detect`, map coordinates and areas, input checks, memory use |
| [NAIP demo](docs/demo/README.md) | Three Texas areas, 2018 → 2022: what the models got right and wrong |
| [NAIP diagnosis](docs/naip-diagnosis.md) | Why the U-Net misses new houses on NAIP: colour/contrast and blur, tested without retraining |
| [Decision log](docs/decisions.md) | Key decisions across all phases: options, choice, reason, how it was checked |
| [OSM check](docs/osm-check.md) | Whether OpenStreetMap history can score the NAIP areas: not yet, coverage is too thin |
| [Data and license](docs/data-and-license.md) | Dataset and weight terms, what is not published, third-party code, citation |

Every number on these pages comes from a real run, and each page ends with the commands that reproduce it.

Built with [Claude Code](https://claude.com/claude-code) as the coding assistant. The developer designed the
phases, set the evaluation and licensing rules, reviewed every result, and made the calls recorded in the
[decision log](docs/decisions.md).

## License and data

- **Code:** [MIT](LICENSE). This covers the code only.
- **LEVIR-CD** (Chen & Shi, 2020): academic, non-commercial use only. Not included here.
- **NVIDIA MiT-b0 encoder weights:** non-commercial. The limit extends to models fine-tuned from them.
- **Weights:** none are published (pretrained, trained, ONNX or INT8), and no container image is pushed to a
  registry.
- **Demo imagery:** NAIP, USDA, public domain.
- **Citing:** see [CITATION.cff](CITATION.cff), which also cites LEVIR-CD.

Details: [docs/data-and-license.md](docs/data-and-license.md).

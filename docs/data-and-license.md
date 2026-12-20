# Data and license

[README](../README.md) · [Phase 1](phase1.md) · [Phase 2](phase2.md) · [Phase 3](phase3.md) · [Phase 4](phase4.md) · [GeoTIFF input](geotiff.md) · [NAIP demo](demo/README.md) · [Data and license](data-and-license.md)

**Code license:** the code in this repository is released under the [MIT License](../LICENSE)
(copyright Saikirangoudvennachad). The MIT license covers **the code only**. It does not change the terms of the
LEVIR-CD data or of the NVIDIA MiT-b0 weights: both stay non-commercial, as described below, and so does any model
trained from them. No weights are published.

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
gitignored). **The Docker image contains no model** (it is mounted at run time) and is not pushed to any
registry. Train and export your own with the commands in the [README quick start](../README.md#quick-start)
and the phase pages.

Third-party code: ONNX Runtime (MIT, downloaded at build time, not committed) and stb (public domain / MIT,
vendored in `cpp/vendor/stb/`). Local Kubernetes tooling: kind, kubectl and metrics-server (Apache-2.0),
downloaded at pinned versions with sha256 checks into `tools/` (gitignored), not committed. The polygon cleanup
follows the approach of the author's earlier
[aerial-polygon-cleanup](https://github.com/Saikirangoudvennachad/aerial-polygon-cleanup) project.

**Demo imagery:** the [NAIP demo](demo/README.md) uses NAIP aerial imagery from the USDA Farm Production and
Conservation Business Center, which is in the U.S. public domain
([The National Map item information](https://imagery.nationalmap.gov/arcgis/rest/services/USGSNAIPImagery/ImageServer/info/iteminfo)).
It was accessed through the Microsoft Planetary Computer. The demo shows only NAIP imagery and no LEVIR-CD
images: the LEVIR-CD terms limit use to academic purposes and refer to the Google Earth terms, and they do not
clearly allow showing sample images in a public README.

**GeoTIFF support:** [rasterio](https://github.com/rasterio/rasterio) (BSD-3-Clause), whose wheels bundle GDAL
(MIT). It is installed from PyPI and not committed.

Citation (also in [CITATION.cff](../CITATION.cff)):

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

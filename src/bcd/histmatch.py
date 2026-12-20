"""Histogram matching (histogram specification) of RGB uint8 images to a reference histogram.

Per channel, each image on its own: LUT[v] = the smallest level r with CDF_ref(r) >= CDF_image(v), so the
image's cumulative distribution is mapped onto the reference's. The default reference is the pooled histogram
of every LEVIR-CD train pixel (assets/levir_train_histogram.json: counts only, no images).

Used as an opt-in inference option (bcd detect --match-histogram, the service's match_histogram field) for
imagery whose colour and contrast differ from LEVIR-CD, such as NAIP. On clean LEVIR-CD val it lowers the
U-Net INT8 static model's F1 from 0.8721 to 0.8054, so it is not the default.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).with_name("assets")


@cache
def reference(name: str = "levir_train_histogram.json") -> np.ndarray:
    """[3, 256] int64 counts from bcd/assets/<name>."""
    counts = np.array(json.loads((ASSETS / name).read_text())["counts"], dtype=np.int64)
    if counts.shape != (3, 256):
        raise ValueError(f"{name}: expected 3 x 256 counts, got {counts.shape}")
    return counts


def match_lut(src_hist: np.ndarray, ref_hist: np.ndarray) -> np.ndarray:
    """256-entry uint8 lookup table mapping the source histogram onto the reference."""
    cs = np.cumsum(src_hist) / max(src_hist.sum(), 1)
    cr = np.cumsum(ref_hist) / ref_hist.sum()
    return np.clip(np.searchsorted(cr, cs, side="left"), 0, 255).astype(np.uint8)


def histogram(img: np.ndarray, valid: np.ndarray | None = None) -> np.ndarray:
    """[3, 256] counts of an HWC uint8 image (optionally only the pixels where valid is True)."""
    px = img.reshape(-1, 3) if valid is None else img[valid]
    return np.stack([np.bincount(px[:, c], minlength=256) for c in range(3)])


def luts(hist: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """[3, 256] uint8 lookup tables, one per channel."""
    return np.stack([match_lut(hist[c], ref[c]) for c in range(3)])


def apply(img: np.ndarray, tables: np.ndarray) -> np.ndarray:
    out = np.empty_like(img)
    for c in range(3):
        out[..., c] = tables[c][img[..., c]]
    return out


def histmatch(img: np.ndarray, ref: np.ndarray | None = None) -> np.ndarray:
    """Match an HWC uint8 RGB image to ref (default: the LEVIR-CD train reference)."""
    ref = reference() if ref is None else ref
    return apply(img, luts(histogram(img), ref))

"""Torch-free inference with an exported ONNX model: numpy + onnxruntime only (used by the web service).

Same steps as the Python evaluation (bcd.data, bcd.engine) and the C++ program (cpp/src/main.cpp):
non-overlapping 256x256 tiles in row-major order, (pixel / 255 - mean) / std with ImageNet statistics,
sigmoid, and the binned rule floor(p * 1000) >= round(threshold * 1000). The threshold is the top-level
"threshold" of the model's threshold.json.
"""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

TILE = 256
BINS = 1000
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def load_rgb(src: str | Path | bytes) -> np.ndarray:
    """PNG/JPEG path or bytes -> HWC uint8 RGB."""
    from PIL import Image

    with Image.open(io.BytesIO(src) if isinstance(src, bytes) else src) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def to_tiles(img: np.ndarray) -> np.ndarray:
    """HWC uint8 (sides multiples of 256) -> [n, 3, 256, 256] float32, normalised, row-major tiles."""
    h, w, _ = img.shape
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    t = x.reshape(h // TILE, TILE, w // TILE, TILE, 3).transpose(0, 2, 4, 1, 3)
    return np.ascontiguousarray(t.reshape(-1, 3, TILE, TILE))


def from_tiles(t: np.ndarray, h: int, w: int) -> np.ndarray:
    """[n, 256, 256] -> [h, w], inverse of the tile order of to_tiles."""
    return t.reshape(h // TILE, w // TILE, TILE, TILE).transpose(0, 2, 1, 3).reshape(h, w)


def sigmoid(x: np.ndarray) -> np.ndarray:
    # clipped to +-80 so exp cannot overflow; changes p by < 2e-35, so the binned mask is unchanged
    return (1.0 / (1.0 + np.exp(-np.clip(x.astype(np.float32), -80.0, 80.0)))).astype(np.float32)


def binarize(prob: np.ndarray, threshold: float) -> np.ndarray:
    bins = np.clip(np.floor(prob * np.float32(BINS)), 0, BINS - 1)
    return bins >= round(threshold * BINS)


def read_threshold(path: Path) -> float:
    t = json.loads(Path(path).read_text())["threshold"]
    if not 0.0 < float(t) < 1.0:
        raise ValueError(f"bad threshold {t!r} in {path}")
    return float(t)


@dataclass
class Prediction:
    prob: np.ndarray  # [H, W] float32
    mask: np.ndarray  # [H, W] bool


class Predictor:
    """An ONNX change-detection model on onnxruntime CPU with its val-selected threshold."""

    def __init__(self, model_path: str | Path, threshold_path: str | Path | None = None, threads: int = 0):
        import onnxruntime as ort

        self.model_path = Path(model_path)
        self.threshold_path = Path(threshold_path) if threshold_path else self.model_path.with_name("threshold.json")
        self.threshold = read_threshold(self.threshold_path)
        meta_path = self.model_path.with_name("export.json")
        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        self.sha256 = hashlib.sha256(self.model_path.read_bytes()).hexdigest()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.session = ort.InferenceSession(str(self.model_path), opts, providers=["CPUExecutionProvider"])

    @property
    def version(self) -> str:
        """Short identifier of the exact model file: model name, precision and sha256 prefix."""
        name = self.meta.get("model", self.model_path.parent.name)
        return f"{name}-{self.meta.get('precision', 'unknown')}-{self.sha256[:12]}"

    def logits(self, a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return self.session.run(["logits"], {"before": a, "after": b})[0]

    def predict(self, before: np.ndarray, after: np.ndarray) -> Prediction:
        h, w, _ = before.shape
        prob = from_tiles(sigmoid(self.logits(to_tiles(before), to_tiles(after))), h, w)
        return Prediction(prob=prob, mask=binarize(prob, self.threshold))

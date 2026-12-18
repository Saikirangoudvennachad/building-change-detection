"""Smoke test for the C++ program (cpp/, bcd_infer) with a random-weight export and a generated image pair.

Skipped unless the binary has been built (cmake -S cpp -B cpp/build && cmake --build cpp/build), or
BCD_INFER points at it. CI builds it before running the tests.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from bcd.data import normalize
from bcd.engine import binarize
from bcd.models import build_model
from bcd.onnx_export import TILE, OrtModel, export

BINARY = Path(os.environ.get("BCD_INFER", Path(__file__).resolve().parents[1] / "cpp" / "build" / "bcd_infer"))
# CI sets BCD_REQUIRE_CPP=1 so that a missing binary fails instead of skipping.
pytestmark = pytest.mark.skipif(not BINARY.exists() and not os.environ.get("BCD_REQUIRE_CPP"),
                                reason=f"C++ binary not built ({BINARY})")


def _python_mask(model: OrtModel, a: np.ndarray, b: np.ndarray, threshold: float) -> np.ndarray:
    h, w, _ = a.shape
    origins = [(y, x) for y in range(0, h, TILE) for x in range(0, w, TILE)]
    ta = torch.stack([normalize(a[y:y + TILE, x:x + TILE]) for y, x in origins])
    tb = torch.stack([normalize(b[y:y + TILE, x:x + TILE]) for y, x in origins])
    pred = binarize(torch.sigmoid(model(ta, tb)), threshold).numpy()
    out = np.zeros((h, w), dtype=bool)
    for (y, x), p in zip(origins, pred):
        out[y:y + TILE, x:x + TILE] = p
    return out


@pytest.fixture(scope="module")
def setup(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("cpp")
    torch.manual_seed(0)
    export(build_model("siamese_unet").eval(), d / "model.onnx")
    rng = np.random.default_rng(0)
    # 256 rows x 512 cols: two tiles side by side, so a wrong tile order would show.
    a = rng.integers(0, 256, (256, 512, 3), dtype=np.uint8)
    b = a.copy()
    b[64:192, 300:460] = rng.integers(0, 256, (128, 160, 3), dtype=np.uint8)
    Image.fromarray(a).save(d / "a.png")
    Image.fromarray(b).save(d / "b.png")
    # Threshold at the median probability (2 decimals), so the mask has both classes. A curve entry with
    # its own "threshold" comes first: the program must read the top-level key.
    prob = torch.sigmoid(OrtModel(d / "model.onnx")(*(torch.stack([normalize(x[:, :TILE]), normalize(x[:, TILE:])])
                                                      for x in (a, b))))
    t = round(float(prob.median()), 2)
    (d / "threshold.json").write_text(json.dumps({"curve": [{"threshold": 0.999}], "threshold": t}))
    return d


def _run(d: Path, *extra: str) -> subprocess.CompletedProcess:
    cmd = [str(BINARY), "--model", str(d / "model.onnx"), "--before", str(d / "a.png"),
           "--after", str(d / "b.png"), "--out", str(d / "mask.png"), *extra]
    return subprocess.run(cmd, check=False, capture_output=True, text=True)


def test_cpp_mask_matches_python_onnx(setup: Path):
    r = _run(setup)
    assert r.returncode == 0, r.stderr
    t = json.loads((setup / "threshold.json").read_text())["threshold"]
    assert f"threshold {t}" in r.stderr
    cpp = np.asarray(Image.open(setup / "mask.png"))
    assert cpp.shape == (256, 512) and set(np.unique(cpp)) <= {0, 255}
    a, b = (np.asarray(Image.open(setup / f)) for f in ("a.png", "b.png"))
    ref = _python_mask(OrtModel(setup / "model.onnx"), a, b, t)
    # Random weights put the probabilities in a narrow band around the threshold: a hard case for the
    # floor(p * 1000) bin rule. Allow a few boundary pixels from sigmoid rounding, nothing more.
    assert ref.any() and (~ref).any()
    assert ((cpp > 127) != ref).mean() < 1e-3


def test_cpp_threshold_file_is_used(setup: Path):
    (setup / "t2.json").write_text(json.dumps({"threshold": 0.999}))  # above every random-model probability
    assert _run(setup, "--threshold-json", str(setup / "t2.json")).returncode == 0
    assert not np.asarray(Image.open(setup / "mask.png")).any()


def test_cpp_bench_prints_timings(setup: Path):
    r = _run(setup, "--bench", "2", "--warmup", "1", "--threads", "1")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout)
    assert out["threads"] == 1 and out["tiles_per_pair"] == 2
    assert len(out["tile_ms"]) == len(out["pair_ms"]) == len(out["e2e_ms"]) == 2
    assert out["peak_rss_bytes"] > 0


def test_cpp_rejects_size_not_multiple_of_tile(setup: Path, tmp_path: Path):
    Image.fromarray(np.zeros((100, 256, 3), np.uint8)).save(tmp_path / "small.png")
    r = subprocess.run([str(BINARY), "--model", str(setup / "model.onnx"), "--before", str(tmp_path / "small.png"),
                        "--after", str(tmp_path / "small.png"), "--out", str(tmp_path / "m.png")],
                       check=False, capture_output=True, text=True)
    assert r.returncode == 1 and "multiple of 256" in r.stderr

"""INT8 quantization of a random-weight export, calibrated on synthetic train tiles."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from bcd import quantize
from bcd.models import build_model
from bcd.onnx_export import OrtModel, export


@pytest.mark.parametrize("mode", ["dynamic", "static"])
def test_quantized_model_runs_and_records_settings(mode: str, fake_levir: Path, tmp_path: Path):
    torch.manual_seed(0)
    model = build_model("siamese_unet").eval()
    fp32 = tmp_path / "fp32"
    export(model, fp32 / "model.onnx")
    (fp32 / "export.json").write_text(json.dumps({"model": "siamese_unet", "precision": "fp32"}))
    out = tmp_path / mode
    assert quantize.main(["--fp32", str(fp32), "--mode", mode, "--out", str(out), "--data", str(fake_levir),
                          "--calib-tiles", "8", "--seed", "42"]) == 0
    meta = json.loads((out / "export.json").read_text())
    assert meta["precision"] == f"int8_{mode}"
    assert (out / "model.onnx").stat().st_size < (fp32 / "model.onnx").stat().st_size / 2
    assert not (out / "preprocessed.onnx").exists()
    if mode == "static":
        cal = meta["quantization"]["calibration_set"]
        assert cal["split"] == "train" and cal["seed"] == 42 and len(cal["tile_ids"]) == 8
    a, b = torch.randn(2, 3, 256, 256), torch.randn(2, 3, 256, 256)
    got = OrtModel(out / "model.onnx")(a, b)
    assert got.shape == (2, 256, 256) and torch.isfinite(got).all()

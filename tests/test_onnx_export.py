"""ONNX export parity with random-weight models (no trained weights needed)."""

from __future__ import annotations

import json
from pathlib import Path

import onnx
import pytest
import torch

from bcd import evaluate as evaluate_cli
from bcd.models import build_model
from bcd.onnx_export import OPSET, OrtModel, export


@pytest.mark.parametrize("name", ["siamese_unet", "segformer_b0"])
def test_export_matches_pytorch_and_batch_is_dynamic(name: str, tmp_path: Path):
    torch.manual_seed(0)
    model = build_model(name).eval()
    path = tmp_path / "model.onnx"
    export(model, path)
    proto = onnx.load(str(path))
    assert [i.name for i in proto.graph.input] == ["before", "after"]
    assert [o.name for o in proto.graph.output] == ["logits"]
    assert {o.version for o in proto.opset_import if o.domain in ("", "ai.onnx")} == {OPSET}
    sess = OrtModel(path)
    for n in (1, 3):  # batch sizes other than the export example's 2
        a, b = torch.randn(n, 3, 256, 256), torch.randn(n, 3, 256, 256)
        with torch.no_grad():
            ref = model(a, b)
        got = sess(a, b)
        assert got.shape == ref.shape == (n, 256, 256)
        assert (got - ref).abs().max() < 1e-3


def test_evaluate_cli_accepts_onnx(fake_levir: Path, tmp_path: Path):
    torch.manual_seed(0)
    model = build_model("siamese_unet").eval()
    path = tmp_path / "exp" / "model.onnx"
    export(model, path)
    torch.save({"model": "siamese_unet", "state_dict": model.state_dict(), "epoch": 0}, tmp_path / "ref.pt")
    common = ["--data", str(fake_levir), "--split", "val", "--threshold", "0.5", "--workers", "0",
              "--device", "cpu", "--no-mlflow"]
    assert evaluate_cli.main([*common, "--checkpoint", str(path), "--out", str(tmp_path / "o.json")]) == 0
    assert evaluate_cli.main([*common, "--checkpoint", str(tmp_path / "ref.pt"), "--out", str(tmp_path / "p.json")]) == 0
    o, p = (json.loads((tmp_path / f).read_text()) for f in ("o.json", "p.json"))
    assert o["backend"] == "onnxruntime-cpu" and p["backend"] == "pytorch-cpu"
    total = 512 * 512
    assert o["tp"] + o["fp"] + o["fn"] + o["tn"] == total
    # identical up to pixels whose score sits within float rounding of the threshold
    assert abs((o["tp"] + o["fp"]) - (p["tp"] + p["fp"])) <= total * 1e-4

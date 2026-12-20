"""Web service with a random-weight ONNX model (no trained weights): happy path, every validation error,
/metrics and the confidence-log format."""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from bcd.infer import Predictor
from bcd.models import build_model
from bcd.onnx_export import export
from bcd.service import Settings, create_app

LOG_KEYS = {"ts", "request_id", "model_version", "threshold", "format", "match_histogram",
            "width", "height", "latency_ms", "buildings",
            "mean_prob_in_polygons", "near_threshold_share"}


def png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("model")
    torch.manual_seed(0)
    export(build_model("siamese_unet").eval(), d / "model.onnx")
    (d / "threshold.json").write_text(json.dumps({"threshold": 0.5}))
    (d / "export.json").write_text(json.dumps({"model": "siamese_unet", "precision": "fp32"}))
    a, b = pair()
    prob = Predictor(d / "model.onnx").predict(a, b).prob
    # median probability: a mask with both classes for the random model
    t = round(float(np.median(prob)), 2)
    (d / "threshold.json").write_text(json.dumps({"curve": [{"threshold": 0.9}], "threshold": t}))
    return d


def pair(h: int = 256, w: int = 512) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (h, w, 3), dtype=np.uint8)
    b = a.copy()
    b[h // 4:3 * h // 4, w // 2:w // 2 + w // 4] = rng.integers(0, 256, (h // 2, w // 4, 3), dtype=np.uint8)
    return a, b


def client(model_dir: Path, tmp_path: Path, **kw) -> TestClient:
    s = Settings(model=model_dir / "model.onnx", log_dir=tmp_path / "logs", **kw)
    return TestClient(create_app(s))


def post(c: TestClient, a: bytes, b: bytes, **form):
    return c.post("/predict", files={"before": ("a.png", a, "image/png"), "after": ("b.png", b, "image/png")},
                  data=form)


def test_health_ready_and_predict(model_dir: Path, tmp_path: Path):
    a, b = pair()
    with client(model_dir, tmp_path) as c:
        assert c.get("/healthz").json() == {"status": "ok"}
        r = c.get("/readyz")
        assert r.status_code == 200 and r.json()["ready"]
        r = post(c, png(a), png(b), include_mask="true")
        assert r.status_code == 200, r.text
        body = r.json()
        assert r.headers["X-Request-ID"] == body["request_id"]
        assert body["image"] == {"width": 512, "height": 256, "format": "image"}
        thr = json.loads((model_dir / "threshold.json").read_text())["threshold"]
        assert body["model"]["threshold"] == thr and body["model"]["version"].startswith("siamese_unet-")
        gj = body["geojson"]
        assert gj["type"] == "FeatureCollection" and gj["coordinate_system"] == "pixel"
        assert body["summary"]["buildings"] == len(gj["features"])
        mask = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["mask_png_base64"])))) > 127
        expected = Predictor(model_dir / "model.onnx").predict(a, b).mask
        assert (mask == expected).all()

        r = post(c, png(a), png(b), transform="0.5,0,1000,0,-0.5,2000")
        assert r.status_code == 200 and r.json()["geojson"]["coordinate_system"] == "affine"
        assert "mask_png_base64" not in r.json()

        m = c.get("/metrics").text
        assert 'bcd_requests_total{endpoint="/predict",status="200"} 2.0' in m
        assert "bcd_predict_latency_seconds_bucket" in m

    lines = (tmp_path / "logs").glob("predictions-*.jsonl")
    records = [json.loads(line) for f in lines for line in f.read_text().splitlines()]
    assert len(records) == 2
    for rec in records:
        assert set(rec) == LOG_KEYS
        assert rec["width"] == 512 and rec["threshold"] == thr and 0 <= rec["near_threshold_share"] <= 1
    assert records[0]["request_id"] == body["request_id"]
    assert all(len(json.dumps(rec)) < 400 for rec in records)  # no image data


@pytest.mark.parametrize("case, status, reason", [
    ("not_image", 415, "unsupported_type"),
    ("corrupt_png", 400, "undecodable"),
    ("size_mismatch", 422, "size_mismatch"),
    ("not_multiple", 422, "size_not_multiple"),
    ("too_large", 413, "too_large"),
    ("too_many_bytes", 413, "too_many_bytes"),
    ("bad_transform", 422, "bad_transform"),
])
def test_validation_errors(model_dir: Path, tmp_path: Path, case: str, status: int, reason: str):
    a, b = pair()
    ok_a, ok_b, form, kw = png(a), png(b), {}, {}
    if case == "not_image":
        ok_a = b"hello, not an image"
    elif case == "corrupt_png":
        ok_a = ok_a[:100]
    elif case == "size_mismatch":
        ok_b = png(pair(256, 256)[1])
    elif case == "not_multiple":
        ok_a, ok_b = png(a[:200]), png(b[:200])
    elif case == "too_large":
        kw["max_side"] = 256
    elif case == "too_many_bytes":
        kw["max_bytes"] = 1000
    elif case == "bad_transform":
        form["transform"] = "1,2,3"
    with client(model_dir, tmp_path, **kw) as c:
        r = post(c, ok_a, ok_b, **form)
        assert r.status_code == status, r.text
        assert r.json()["error"] == reason and r.json()["detail"]
        assert f'bcd_errors_total{{reason="{reason}"}} 1.0' in c.get("/metrics").text
    assert not list((tmp_path / "logs").glob("*.jsonl"))  # rejected requests are not logged


def test_missing_file_is_422(model_dir: Path, tmp_path: Path):
    with client(model_dir, tmp_path) as c:
        r = c.post("/predict", files={"before": ("a.png", png(pair()[0]), "image/png")})
        assert r.status_code == 422


def test_not_ready_without_model(tmp_path: Path):
    s = Settings(model=tmp_path / "missing.onnx", log_dir=tmp_path / "logs")
    with TestClient(create_app(s)) as c:
        assert c.get("/healthz").status_code == 200
        r = c.get("/readyz")
        assert r.status_code == 503 and not r.json()["ready"]
        a, b = pair()
        r = post(c, png(a), png(b))
        assert r.status_code == 503 and r.json()["error"] == "not_ready"

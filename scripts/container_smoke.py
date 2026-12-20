"""Smoke test of the service image with a random-weight model (no trained weights): used by CI.

    docker build -t bcd-service:ci .
    uv run python scripts/container_smoke.py --image bcd-service:ci

Exports a random-weight U-Net to exports/random_smoke/ (gitignored; under the project so that Docker on
Colima, which shares only $HOME, can mount it), starts the container with that folder mounted read-only,
waits for /readyz, then checks /predict on a generated 512x512 pair, one validation error and /metrics.
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import time
from pathlib import Path

import httpx
import numpy as np
import torch
from PIL import Image

from bcd.models import build_model
from bcd.onnx_export import export


def png(arr: np.ndarray) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return buf.getvalue()


def geotiff(arr: np.ndarray) -> bytes:
    """A 3-band uint8 GeoTIFF in UTM 14N with 0.5 m pixels."""
    from rasterio.io import MemoryFile
    from rasterio.transform import from_origin

    h, w, _ = arr.shape
    with MemoryFile() as mem:
        with mem.open(driver="GTiff", height=h, width=w, count=3, dtype="uint8", crs="EPSG:32614",
                      transform=from_origin(620000.0, 3350000.0, 0.5, 0.5)) as dst:
            dst.write(arr.transpose(2, 0, 1))
        return mem.read()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", default="bcd-service:ci")
    ap.add_argument("--port", type=int, default=18080)
    ap.add_argument("--model-dir", type=Path, default=Path("exports/random_smoke"))
    args = ap.parse_args()

    d = args.model_dir.resolve()
    d.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(0)
    export(build_model("siamese_unet").eval(), d / "model.onnx")
    (d / "threshold.json").write_text(json.dumps({"threshold": 0.5}))
    (d / "export.json").write_text(json.dumps({"model": "siamese_unet", "precision": "random-weights"}))

    name = "bcd-smoke"
    subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)
    subprocess.run(["docker", "run", "-d", "--name", name, "-p", f"{args.port}:8000", "-v", f"{d}:/models:ro",
                    args.image], check=True)
    url = f"http://127.0.0.1:{args.port}"
    try:
        for _ in range(60):
            try:
                if httpx.get(f"{url}/readyz", timeout=2).status_code == 200:
                    break
            except httpx.TransportError:
                pass
            time.sleep(1)
        ready = httpx.get(f"{url}/readyz", timeout=5)
        assert ready.status_code == 200, ready.text
        rng = np.random.default_rng(0)
        a = rng.integers(0, 256, (512, 512, 3), dtype=np.uint8)
        b = a.copy()
        b[100:300, 200:400] = 0
        r = httpx.post(f"{url}/predict", timeout=120, data={"include_mask": "true"},
                       files={"before": ("a.png", png(a), "image/png"), "after": ("b.png", png(b), "image/png")})
        assert r.status_code == 200, r.text
        body = r.json()
        assert body["image"] == {"width": 512, "height": 512, "format": "image"}
        assert body["geojson"]["type"] == "FeatureCollection" and "mask_png_base64" in body
        bad = httpx.post(f"{url}/predict", timeout=30,
                         files={"before": ("a.png", png(a[:300]), "image/png"),
                                "after": ("b.png", png(b[:300]), "image/png")})
        assert bad.status_code == 422 and bad.json()["error"] == "size_not_multiple", bad.text
        # GeoTIFF pair of a size that is not a multiple of 256: padded inside, EPSG:4326 out
        g = httpx.post(f"{url}/predict", timeout=120,
                       files={"before": ("a.tif", geotiff(a[:300, :400]), "image/tiff"),
                              "after": ("b.tif", geotiff(b[:300, :400]), "image/tiff")})
        assert g.status_code == 200, g.text
        gbody = g.json()
        assert gbody["image"]["format"] == "geotiff" and gbody["image"]["crs"] == "EPSG:32614", gbody["image"]
        assert gbody["geojson"]["metadata"]["coordinates"].startswith("EPSG:4326")
        # the histogram-matching option needs the packaged reference histogram (bcd/assets)
        hm = httpx.post(f"{url}/predict", timeout=120, data={"match_histogram": "true"},
                        files={"before": ("a.png", png(a), "image/png"), "after": ("b.png", png(b), "image/png")})
        assert hm.status_code == 200 and hm.json()["model"]["match_histogram"] is True, hm.text
        metrics = httpx.get(f"{url}/metrics", timeout=5).text
        assert 'bcd_requests_total{endpoint="/predict",status="200"} 3.0' in metrics
        user = subprocess.run(["docker", "exec", name, "id", "-u"], capture_output=True, text=True,
                              check=True).stdout.strip()
        assert user != "0", "container runs as root"
        torch_check = subprocess.run(["docker", "exec", name, "python", "-c", "import torch"], capture_output=True,
                                     check=False)
        assert torch_check.returncode != 0, "torch found in the runtime image"
        print(json.dumps({"readyz": ready.json(), "summary": body["summary"],
                          "geotiff_summary": gbody["summary"], "uid": user,
                          "torch_in_image": False}, indent=2))
    finally:
        logs = subprocess.run(["docker", "logs", name], capture_output=True, text=True, check=False)
        print(logs.stdout[-2000:], logs.stderr[-2000:])
        subprocess.run(["docker", "rm", "-f", name], capture_output=True, check=False)


if __name__ == "__main__":
    main()

"""Masks from the running web service (e.g. the Docker container) vs the C++ program's masks, on the test split.

    docker run -d --name bcd -p 8000:8000 -v "$PWD/exports/siamese_unet/int8_static:/models:ro" bcd-service
    uv run python scripts/service_parity.py --url http://localhost:8000 --reference exports/siamese_unet/int8_static

The service's mask (include_mask=true) is the raw thresholded model output, before polygon cleanup. The
reference masks are <reference>/cpp_masks/*.png from scripts/cpp_parity.py, which equal the Python
onnxruntime masks. Writes <reference>/service_parity.json.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from pathlib import Path

import httpx
import numpy as np
from PIL import Image


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--url", default="http://localhost:8000")
    ap.add_argument("--reference", type=Path, default=Path("exports/siamese_unet/int8_static"))
    ap.add_argument("--data", type=Path, default=Path("data/LEVIR-CD"))
    args = ap.parse_args()

    split = args.data / "test"
    names = sorted(f.name for f in (split / "A").iterdir() if f.suffix == ".png")
    ready = httpx.get(f"{args.url}/readyz", timeout=10).json()
    differ, pairs_differing, versions, seconds = 0, [], set(), 0.0
    with httpx.Client(timeout=120) as c:
        for name in names:
            t0 = time.perf_counter()
            r = c.post(f"{args.url}/predict", data={"include_mask": "true"},
                       files={"before": (name, (split / "A" / name).read_bytes(), "image/png"),
                              "after": (name, (split / "B" / name).read_bytes(), "image/png")})
            seconds += time.perf_counter() - t0
            r.raise_for_status()
            body = r.json()
            versions.add(body["model"]["version"])
            mask = np.asarray(Image.open(io.BytesIO(base64.b64decode(body["mask_png_base64"])))) > 127
            ref = np.asarray(Image.open(args.reference / "cpp_masks" / name)) > 127
            d = int((mask != ref).sum())
            differ += d
            if d:
                pairs_differing.append({"pair": name, "pixels": d})
    result = {"url": args.url, "readyz": ready, "model_versions": sorted(versions), "pairs": len(names),
              "pixels": len(names) * ref.size, "disagreeing_pixels": differ,
              "pairs_with_disagreement": pairs_differing, "reference": str(args.reference / "cpp_masks"),
              "wall_seconds": round(seconds, 1)}
    (args.reference / "service_parity.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

"""Parity of the C++ program (cpp/, bcd_infer) with the Python onnxruntime path, on the test split.

For every test pair: the Python side reads the PNGs, normalises, tiles, runs the ONNX model through
onnxruntime (Python, CPU) and thresholds with bcd.engine.binarize at the model's threshold.json; the C++
side runs `bcd_infer` on the same PNGs and writes a mask PNG. The script counts pixels where the two
masks disagree and scores both against the labels (pooled tp/fp/fn/tn, F1, IoU). It also checks that
the Python pooled counts equal the model's eval_test.json.

    uv run python scripts/cpp_parity.py exports/siamese_unet/fp32

Writes <model dir>/cpp_parity.json. C++ masks go to <model dir>/cpp_masks/ (gitignored with exports/).
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

from bcd.data import _load_mask, _load_rgb, list_pairs, normalize
from bcd.engine import binarize
from bcd.metrics import ChangeMetrics
from bcd.onnx_export import TILE, OrtModel


def tiles(img: np.ndarray) -> torch.Tensor:
    """HWC uint8 -> [n, 3, TILE, TILE], row-major tile order (as LevirCD.tile_origin)."""
    h, w, _ = img.shape
    return torch.stack([normalize(img[y:y + TILE, x:x + TILE])
                        for y in range(0, h, TILE) for x in range(0, w, TILE)])


def untile(t: torch.Tensor, h: int, w: int) -> np.ndarray:
    cols = w // TILE
    out = np.zeros((h, w), dtype=bool)
    for i in range(t.shape[0]):
        y, x = (i // cols) * TILE, (i % cols) * TILE
        out[y:y + TILE, x:x + TILE] = t[i].numpy()
    return out


def counts(m: ChangeMetrics) -> dict:
    return {"tp": m.tp, "fp": m.fp, "fn": m.fn, "tn": m.tn, "f1": m.f1, "iou": m.iou}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("model_dir", type=Path, help="folder with model.onnx, threshold.json, eval_test.json")
    ap.add_argument("--data", type=Path, default=Path("data/LEVIR-CD"))
    ap.add_argument("--binary", type=Path, default=Path("cpp/build/bcd_infer"))
    args = ap.parse_args()

    model_path = args.model_dir / "model.onnx"
    threshold = json.loads((args.model_dir / "threshold.json").read_text())["threshold"]
    split = args.data / "test"
    names = list_pairs(split)
    mask_dir = args.model_dir / "cpp_masks"
    mask_dir.mkdir(exist_ok=True)
    model = OrtModel(model_path)

    py, cpp = ChangeMetrics(), ChangeMetrics()
    disagree, pairs_differing, cpp_seconds = 0, [], 0.0
    for i, name in enumerate(names):
        a, b = _load_rgb(split / "A" / name), _load_rgb(split / "B" / name)
        label = torch.from_numpy(_load_mask(split / "label" / name).astype(bool))
        h, w, _ = a.shape
        prob = torch.sigmoid(model(tiles(a), tiles(b)))
        py_mask = torch.from_numpy(untile(binarize(prob, threshold), h, w))

        out = mask_dir / name
        t0 = time.perf_counter()
        subprocess.run([str(args.binary), "--model", str(model_path), "--before", str(split / "A" / name),
                        "--after", str(split / "B" / name), "--out", str(out)],
                       check=True, capture_output=True)
        cpp_seconds += time.perf_counter() - t0
        cpp_mask = torch.from_numpy(_load_rgb(out)[..., 0] > 127)

        py.update(py_mask, label)
        cpp.update(cpp_mask, label)
        d = int((py_mask != cpp_mask).sum())
        disagree += d
        if d:
            pairs_differing.append({"pair": name, "pixels": d})
        if (i + 1) % 32 == 0:
            print(f"{i + 1}/{len(names)} pairs, disagreeing pixels so far: {disagree}", flush=True)

    ref = json.loads((args.model_dir / "eval_test.json").read_text())
    ref_counts = {k: ref[k] for k in ("tp", "fp", "fn", "tn")}
    result = {
        "model": str(model_path),
        "threshold": threshold,
        "pairs": len(names),
        "pixels": int(py.tp + py.fp + py.fn + py.tn),
        "disagreeing_pixels": disagree,
        "pairs_with_disagreement": pairs_differing,
        "python_onnx": counts(py),
        "cpp": counts(cpp),
        "eval_test_json": ref_counts,
        "python_matches_eval_test_json": {k: counts(py)[k] for k in ref_counts} == ref_counts,
        "cpp_wall_seconds_incl_process_start": round(cpp_seconds, 1),
        "binary": str(args.binary),
    }
    (args.model_dir / "cpp_parity.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: v for k, v in result.items() if k != "pairs_with_disagreement"}, indent=2))
    print(f"pairs with any disagreement: {len(pairs_differing)}")
    sys.exit(0)


if __name__ == "__main__":
    main()

"""INT8 quantization of an exported FP32 ONNX model (onnxruntime.quantization).

    uv run python -m bcd.quantize --fp32 exports/siamese_unet/fp32 --mode dynamic --out exports/siamese_unet/int8_dynamic
    uv run python -m bcd.quantize --fp32 exports/siamese_unet/fp32 --mode static  --out exports/siamese_unet/int8_static

dynamic: weights INT8 ahead of time, activation scales computed per inference (no calibration data).
static:  QDQ format, per-channel INT8 weights, UINT8 activations with MinMax ranges calibrated on TRAINING tiles
         only (--calib-tiles random non-overlapping 256x256 tiles of the train split, chosen with --seed).
         Validation and test are never used for calibration.

Settings are fixed in advance and not tuned on any split. The quantized model gets no threshold here: run
bcd.select_threshold on it (val only), then bcd.evaluate (test, once). Outputs are weights: they live under the
gitignored exports/ folder and are never committed or published.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from .onnx_export import INPUTS, sha256_of


def calibration_tiles(data: Path, n: int, seed: int) -> tuple[list[int], np.ndarray, np.ndarray]:
    from .data import LevirCD

    ds = LevirCD(data, "train", train=False, crop=256)  # eval-mode tiling of the TRAIN split, no augmentation
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(seed))[:n].tolist()
    items = [ds[i] for i in idx]
    return idx, torch.stack([it["a"] for it in items]).numpy(), torch.stack([it["b"] for it in items]).numpy()


class _Reader:
    """onnxruntime CalibrationDataReader over fixed arrays, batch 8."""

    def __init__(self, a: np.ndarray, b: np.ndarray, batch: int = 8):
        self.batches = iter([{INPUTS[0]: a[i:i + batch], INPUTS[1]: b[i:i + batch]} for i in range(0, len(a), batch)])

    def get_next(self):
        return next(self.batches, None)


def main(argv: list[str] | None = None) -> int:
    import onnxruntime
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_dynamic, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    ap = argparse.ArgumentParser(description="INT8-quantize an exported ONNX model")
    ap.add_argument("--fp32", type=Path, required=True, help="directory with the FP32 model.onnx and export.json")
    ap.add_argument("--mode", choices=["dynamic", "static"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--data", type=Path, default=Path("data/LEVIR-CD"))
    ap.add_argument("--calib-tiles", type=int, default=256)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    src = args.fp32 / "model.onnx"
    pre = args.out / "preprocessed.onnx"
    quant_pre_process(str(src), str(pre))  # shape inference + graph cleanup, as onnxruntime recommends
    dst = args.out / "model.onnx"
    meta = json.loads((args.fp32 / "export.json").read_text())
    meta.pop("parity_val_tiles", None)
    if args.mode == "dynamic":
        quantize_dynamic(str(pre), str(dst), weight_type=QuantType.QInt8)
        q = {"method": "dynamic", "weight_type": "QInt8", "activations": "dynamic per-tensor uint8"}
    else:
        idx, a, b = calibration_tiles(args.data, args.calib_tiles, args.seed)
        quantize_static(str(pre), str(dst), _Reader(a, b), quant_format=QuantFormat.QDQ, per_channel=True,
                        weight_type=QuantType.QInt8, activation_type=QuantType.QUInt8,
                        calibrate_method=CalibrationMethod.MinMax)
        q = {"method": "static", "format": "QDQ", "per_channel": True, "weight_type": "QInt8",
             "activation_type": "QUInt8", "calibration": "MinMax",
             "calibration_set": {"split": "train", "tiles": len(idx), "seed": args.seed,
                                 "selection": "torch.randperm(seed) over eval-mode train tiles", "tile_ids": idx}}
    pre.unlink()
    meta.update({"precision": f"int8_{args.mode}", "quantization": q, "source_fp32": str(src),
                 "onnxruntime": onnxruntime.__version__, "file_bytes": dst.stat().st_size, "sha256": sha256_of(dst)})
    (args.out / "export.json").write_text(json.dumps(meta, indent=2))
    print(f"{dst}: {dst.stat().st_size:,} bytes (fp32 {src.stat().st_size:,})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

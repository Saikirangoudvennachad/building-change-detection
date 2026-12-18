"""Export a trained checkpoint to ONNX, and run ONNX models through the same evaluation code as PyTorch.

Graph contract (both models):
    inputs  "before", "after": float32 [N, 3, 256, 256], ImageNet-normalized RGB ((x/255 - mean) / std)
    output  "logits":          float32 [N, 256, 256], raw change scores (sigmoid -> probability)
N (the batch) is dynamic; height and width are fixed at 256, the tile size every evaluation path uses.

    uv run python -m bcd.onnx_export --checkpoint runs/siamese_unet/best.pt --out exports/siamese_unet/fp32

writes <out>/model.onnx, <out>/export.json (opset, versions, parity) and <out>/threshold.json (copied from the
run directory: the threshold chosen on val for this checkpoint). Exports are weights: they live under the
gitignored exports/ folder and are never committed or published.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import torch
from torch import nn

OPSET = 18
TILE = 256
INPUTS = ("before", "after")
OUTPUT = "logits"


def export(model: nn.Module, path: Path, opset: int = OPSET) -> None:
    """Dynamo-based export with a dynamic batch dimension and fixed 256x256 tiles."""
    import onnx

    model = model.eval().cpu()
    example = (torch.zeros(2, 3, TILE, TILE), torch.zeros(2, 3, TILE, TILE))
    batch = torch.export.Dim("batch", min=1, max=1024)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(model, example, str(path), dynamo=True, opset_version=opset, input_names=list(INPUTS),
                      output_names=[OUTPUT], dynamic_shapes={"a": {0: batch}, "b": {0: batch}},
                      external_data=False, verbose=False)
    proto = onnx.load(str(path))
    onnx.checker.check_model(proto)
    got = {o.version for o in proto.opset_import if o.domain in ("", "ai.onnx")}
    if got != {opset}:
        raise RuntimeError(f"exported default-domain opset {got}, expected {opset}")


class OrtModel:
    """An onnxruntime session that looks like the PyTorch model to bcd.engine (eval(), __call__(a, b))."""

    def __init__(self, path: Path, threads: int = 0):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads  # 0 = onnxruntime default (one per physical core)
        self.path = Path(path)
        self.session = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        meta = self.path.with_name("export.json")
        self.meta = json.loads(meta.read_text()) if meta.exists() else {}

    def eval(self) -> OrtModel:
        return self

    def __call__(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        feed = {INPUTS[0]: a.cpu().numpy(), INPUTS[1]: b.cpu().numpy()}
        return torch.from_numpy(self.session.run([OUTPUT], feed)[0])


def load_model(path: Path, device: torch.device):
    """(model, info) for a .pt checkpoint or a .onnx file; info has 'model', 'epoch', 'params', 'crop'."""
    path = Path(path)
    if path.suffix == ".onnx":
        m = OrtModel(path)
        return m, {"model": m.meta.get("model", path.stem), "epoch": m.meta.get("checkpoint_epoch"),
                   "params": m.meta.get("params"), "crop": TILE, "backend": "onnxruntime-cpu"}
    from .engine import load_checkpoint
    from .models import count_parameters

    model, ckpt = load_checkpoint(path, device)
    return model, {"model": ckpt["model"], "epoch": ckpt.get("epoch"), "params": count_parameters(model),
                   "crop": ckpt.get("config", {}).get("crop", TILE), "backend": f"pytorch-{device.type}"}


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def fixed_val_tiles(data: Path, n: int = 48):
    """The same fixed validation tiles as scripts/score_gap.py (seed-0 permutation of all val tiles)."""
    from .data import LevirCD

    ds = LevirCD(data, "val", train=False, crop=TILE)
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(0))[:n].tolist()
    items = [ds[i] for i in idx]
    return idx, torch.stack([it["a"] for it in items]), torch.stack([it["b"] for it in items])


def parity(model: nn.Module, onnx_path: Path, a: torch.Tensor, b: torch.Tensor, batch: int = 16) -> dict:
    sess = OrtModel(onnx_path)
    diffs = []
    with torch.no_grad():
        for i in range(0, len(a), batch):
            ref = model(a[i:i + batch], b[i:i + batch])
            diffs.append((sess(a[i:i + batch], b[i:i + batch]) - ref).abs().flatten())
    d = torch.cat(diffs).double()
    return {"tiles": len(a), "max_abs_logit_diff": float(d.max()), "mean_abs_logit_diff": float(d.mean())}


def main(argv: list[str] | None = None) -> int:
    import onnx
    import onnxruntime

    from .models import count_parameters

    ap = argparse.ArgumentParser(description="Export a checkpoint to ONNX and check parity on fixed val tiles")
    ap.add_argument("--checkpoint", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True, help="output directory (under exports/)")
    ap.add_argument("--data", type=Path, default=Path("data/LEVIR-CD"))
    ap.add_argument("--opset", type=int, default=OPSET)
    ap.add_argument("--parity-tiles", type=int, default=48)
    args = ap.parse_args(argv)

    from .engine import load_checkpoint

    model, ckpt = load_checkpoint(args.checkpoint, torch.device("cpu"))
    onnx_path = args.out / "model.onnx"
    export(model, onnx_path, args.opset)

    idx, a, b = fixed_val_tiles(args.data, args.parity_tiles)
    info = {
        "model": ckpt["model"],
        "checkpoint": str(args.checkpoint),
        "checkpoint_epoch": ckpt.get("epoch"),
        "params": count_parameters(model),
        "precision": "fp32",
        "opset": args.opset,
        "exporter": "torch.onnx.export(dynamo=True)",
        "inputs": {n: ["N", 3, TILE, TILE] for n in INPUTS},
        "output": {OUTPUT: ["N", TILE, TILE]},
        "normalization": "ImageNet: (x/255 - [0.485, 0.456, 0.406]) / [0.229, 0.224, 0.225], RGB, CHW",
        "torch": torch.__version__,
        "onnx": onnx.__version__,
        "onnxruntime": onnxruntime.__version__,
        "file_bytes": onnx_path.stat().st_size,
        "sha256": sha256_of(onnx_path),
        "parity_val_tiles": {"tile_ids": idx, "seed": 0, **parity(model, onnx_path, a, b)},
    }
    (args.out / "export.json").write_text(json.dumps(info, indent=2))
    thr = args.checkpoint.with_name("threshold.json")
    if thr.exists():
        shutil.copyfile(thr, args.out / "threshold.json")
    print(json.dumps({k: v for k, v in info.items() if k != "parity_val_tiles"}, indent=2))
    p = info["parity_val_tiles"]
    print(f"parity on {p['tiles']} val tiles: max |dlogit| {p['max_abs_logit_diff']:.3g}, "
          f"mean {p['mean_abs_logit_diff']:.3g}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

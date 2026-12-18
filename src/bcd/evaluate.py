"""Evaluate a checkpoint on a LEVIR-CD split (default: the official test split).

Each 1024x1024 image is tiled into non-overlapping 256x256 crops, so every test
pixel is scored once. Metrics are for the 'change' class, accumulated over all
pixels of the split.

    uv run python -m bcd.evaluate --checkpoint runs/siamese_unet/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from torch.utils.data import DataLoader

from . import tracking
from .data import LevirCD
from .engine import evaluate, pick_device
from .onnx_export import load_model


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate on LEVIR-CD")
    ap.add_argument("--checkpoint", type=Path, required=True, help="best.pt, or an exported model.onnx")
    ap.add_argument("--data", type=Path, default=Path("data/LEVIR-CD"))
    ap.add_argument("--split", default="test", choices=["train", "val", "test"])
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--threshold", type=float, default=None,
                    help="default: the validation-selected value in threshold.json next to the checkpoint")
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out", type=Path, default=None, help="JSON output (default: next to the checkpoint)")
    ap.add_argument("--per-image", action="store_true",
                    help="also save tp/fp/fn/tn per image (for the paired bootstrap in scripts/paired_bootstrap.py)")
    ap.add_argument("--tracking-uri", default=None)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)

    if args.threshold is None:
        tfile = args.checkpoint.with_name("threshold.json")
        if not tfile.exists():
            ap.error(f"{tfile} not found: run bcd.select_threshold first or pass --threshold")
        args.threshold = json.loads(tfile.read_text())["threshold"]
        threshold_source = f"{tfile} (selected on val)"
    else:
        threshold_source = "command line"
    device = pick_device(args.device)
    model, info = load_model(args.checkpoint, device)
    ds = LevirCD(args.data, args.split, train=False, crop=info["crop"])
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)

    t0 = time.time()
    per_image = [] if args.per_image else None
    metrics = evaluate(model, loader, device, args.threshold, per_image=per_image,
                       tiles_per_image=ds.tiles_per_image)
    result = {
        "checkpoint": str(args.checkpoint),
        "model": info["model"],
        "params": info["params"],
        "checkpoint_epoch": info["epoch"],
        "backend": info["backend"],
        "split": args.split,
        "images": len(ds.names),
        "tiles": len(ds),
        "threshold": args.threshold,
        "threshold_source": threshold_source,
        "device": str(device),
        "seconds": round(time.time() - t0, 1),
        **metrics.as_dict(),
    }
    if per_image is not None:
        result["per_image"] = [{"name": n, "tp": m.tp, "fp": m.fp, "fn": m.fn, "tn": m.tn}
                               for n, m in zip(ds.names, per_image, strict=True)]
    out = args.out or args.checkpoint.with_name(f"eval_{args.split}.json")
    out.write_text(json.dumps(result, indent=2))
    run_id = None if args.no_mlflow else tracking.run_id_for(args.checkpoint.parent)
    if run_id:
        if args.split == "test":
            metrics = tracking.test_metrics(result)
        else:
            metrics = {f"eval_{args.split}_{k}": result[k] for k in ("f1", "iou", "precision", "recall")}
        tracking.log_metrics(run_id, {**metrics, "eval_threshold": args.threshold}, uri=args.tracking_uri)
        tracking.log_json_artifact(run_id, out, args.tracking_uri)
    print(json.dumps({k: v for k, v in result.items() if k != "per_image"}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

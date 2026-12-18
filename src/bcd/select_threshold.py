"""Pick the decision threshold that maximizes F1 on the VALIDATION split only.

Writes threshold.json next to the checkpoint; bcd.evaluate reads it, so the
test split never influences the threshold.

    uv run python -m bcd.select_threshold --checkpoint runs/siamese_unet/best.pt
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from torch.utils.data import DataLoader

from . import tracking
from .data import LevirCD
from .engine import metrics_from_histograms, pick_device, probability_histograms
from .onnx_export import load_model


def sweep(pos, neg, lo: float = 0.05, hi: float = 0.95, step: float = 0.01) -> list[dict]:
    n = round((hi - lo) / step)
    return [{"threshold": round(lo + i * step, 4), **metrics_from_histograms(pos, neg, lo + i * step).as_dict()}
            for i in range(n + 1)]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Select decision threshold on the validation split")
    ap.add_argument("--checkpoint", type=Path, required=True, help="best.pt, or an exported model.onnx")
    ap.add_argument("--data", type=Path, default=Path("data/LEVIR-CD"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--tracking-uri", default=None)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)

    device = pick_device(args.device)
    model, info = load_model(args.checkpoint, device)
    ds = LevirCD(args.data, "val", train=False, crop=info["crop"])
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=args.workers)
    pos, neg = probability_histograms(model, loader, device)

    curve = sweep(pos, neg)
    best = max(curve, key=lambda r: r["f1"])
    at_half = next(r for r in curve if abs(r["threshold"] - 0.5) < 1e-9)
    result = {
        "checkpoint": str(args.checkpoint),
        "split": "val",
        "criterion": "max F1",
        "threshold": best["threshold"],
        "val_at_selected": best,
        "val_at_0.5": at_half,
        "curve": curve,
    }
    out = args.checkpoint.with_name("threshold.json")
    out.write_text(json.dumps(result, indent=2))
    run_id = None if args.no_mlflow else tracking.run_id_for(args.checkpoint.parent)
    if run_id:
        tracking.log_metrics(run_id, tracking.threshold_metrics(result), uri=args.tracking_uri)
        tracking.log_json_artifact(run_id, out, args.tracking_uri)
    print(f"selected threshold {best['threshold']:.2f}: val F1 {best['f1']:.4f} "
          f"(at 0.50: {at_half['f1']:.4f}); wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

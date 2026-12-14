"""Sanity check: a model that cannot overfit a handful of fixed batches has a bug
(misaligned labels, wrong loss sign, broken skip connections, ...).

Takes the first N training-split tiles (no augmentation) that contain change,
trains on them repeatedly, and reports loss and F1 on those same tiles.

    uv run python scripts/overfit_check.py --batches 2 --steps 300

--separate-dates re-creates the BatchNorm bug this check found (before and after
images run through the encoder in two calls) and writes runs/overfit_check_bug.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

from bcd.data import LevirCD
from bcd.engine import BCEDiceLoss, binarize, pick_device, seed_everything
from bcd.metrics import ChangeMetrics
from bcd.models import build_model


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, default=Path("data/LEVIR-CD"))
    ap.add_argument("--split", default="train")
    ap.add_argument("--model", default="siamese_unet")
    ap.add_argument("--batches", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--steps", type=int, default=300)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--separate-dates", action="store_true",
                    help="reproduce the BatchNorm bug: encode the two dates in separate calls")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.out is None:
        args.out = Path("runs/overfit_check_bug.json" if args.separate_dates else "runs/overfit_check.json")

    seed_everything(args.seed)
    device = pick_device()
    ds = LevirCD(args.data, args.split, train=False)  # fixed tiles, no augmentation
    need = args.batches * args.batch_size
    picked = []
    for i in range(len(ds)):
        s = ds[i]
        if s["mask"].mean() > 0.02:  # at least 2% changed pixels
            picked.append(s)
        if len(picked) == need:
            break
    a = torch.stack([s["a"] for s in picked]).to(device)
    b = torch.stack([s["b"] for s in picked]).to(device)
    m = torch.stack([s["mask"] for s in picked]).to(device)
    batches = [slice(i * args.batch_size, (i + 1) * args.batch_size) for i in range(args.batches)]

    kw = {"separate_dates": True} if args.separate_dates else {}
    model = build_model(args.model, **kw).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = BCEDiceLoss()
    t0, history = time.time(), []
    for step in range(args.steps):
        sl = batches[step % len(batches)]
        model.train()
        loss = loss_fn(model(a[sl], b[sl]), m[sl])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step % 50 == 0 or step == args.steps - 1:
            history.append({"step": step, "loss": round(loss.item(), 5)})
            print(f"step {step:4d}  loss {loss.item():.5f}", flush=True)

    # Score the same tiles in eval mode (running BatchNorm stats), as evaluation does.
    model.eval()
    metrics = ChangeMetrics()
    with torch.no_grad():
        for sl in batches:
            prob = torch.sigmoid(model(a[sl], b[sl])).cpu()
            metrics.update(binarize(prob, 0.5), m[sl].cpu() > 0.5)
    result = {"separate_dates": args.separate_dates, "tiles": len(picked), "split": args.split, "steps": args.steps, "seconds": round(time.time() - t0, 1),
              "changed_pixel_fraction": round(m.mean().item(), 4), "history": history,
              "final_loss": history[-1]["loss"], "train_tiles_metrics": metrics.as_dict()}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"final loss {result['final_loss']:.5f}; F1 on the same tiles {metrics.f1:.4f}; IoU {metrics.iou:.4f}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

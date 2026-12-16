"""Sanity check: a model that cannot overfit a handful of fixed batches has a bug
(misaligned labels, wrong loss sign, broken skip connections, ...).

Takes the first N training-split tiles (no augmentation) that contain change,
trains on them repeatedly, and reports loss and F1 on those same tiles.

    uv run python scripts/overfit_check.py --batches 2 --steps 300

Full-run settings can be added one at a time, to find which one breaks training:
--optimizer adamw --weight-decay 1e-4 [--no-decay-1d] [--schedule onecycle] [--augment]

--separate-dates re-creates the BatchNorm bug this check found (before and after
images run through the encoder in two calls) and writes runs/overfit_check_bug.json.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from bcd.data import LevirCD, augment, normalize
from bcd.engine import BCEDiceLoss, binarize, param_groups, pick_device, seed_everything
from bcd.metrics import ChangeMetrics
from bcd.models import build_model


def batch_dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """BCE + soft Dice over all pixels of the batch at once, so a crop with no change does not
    on its own push every pixel towards 0 (it only does when the whole batch has no change)."""
    prob = torch.sigmoid(logits)
    dice = 1 - (2 * (prob * target).sum() + eps) / (prob.sum() + target.sum() + eps)
    return F.binary_cross_entropy_with_logits(logits, target) + dice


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
    ap.add_argument("--optimizer", choices=("adam", "adamw"), default="adam")
    ap.add_argument("--weight-decay", type=float, default=0.0)
    ap.add_argument("--no-decay-1d", action="store_true",
                    help="no weight decay on 1-D tensors (norm weights, biases)")
    ap.add_argument("--schedule", choices=("constant", "onecycle"), default="constant",
                    help="onecycle = the full run's OneCycleLR (pct_start 0.05) over --steps")
    ap.add_argument("--augment", action="store_true",
                    help="re-augment the fixed tiles every step with the training augmentation")
    ap.add_argument("--empty-tiles", type=int, default=0,
                    help="replace this many of the tiles with tiles that contain no change (the full run's mix)")
    ap.add_argument("--dice", choices=("per-crop", "batch"), default="per-crop",
                    help="per-crop = the training loss (Dice per crop, then averaged); "
                         "batch = Dice summed over the whole batch (test only, not used in training)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    if args.out is None:
        args.out = Path("runs/overfit_check_bug.json" if args.separate_dates else "runs/overfit_check.json")

    seed_everything(args.seed)
    device = pick_device()
    ds = LevirCD(args.data, args.split, train=False)  # fixed tiles, no augmentation
    need = args.batches * args.batch_size
    picked, raw, n_empty, n_changed = [], [], 0, 0
    for i in range(len(ds)):
        s = ds[i]
        if s["mask"].sum() == 0 and n_empty < args.empty_tiles:
            n_empty += 1
        elif s["mask"].mean() > 0.02 and n_changed < need - args.empty_tiles:  # at least 2% changed pixels
            n_changed += 1
        else:
            continue
        picked.append(s)
        img, (y, x), c = s["image_index"], s["origin"].tolist(), ds.crop
        raw.append(tuple(np.asarray(ds.arrays[k][img, y:y + c, x:x + c]) for k in ("A", "B", "label")))
        if len(picked) == need:
            break
    a = torch.stack([s["a"] for s in picked]).to(device)
    b = torch.stack([s["b"] for s in picked]).to(device)
    m = torch.stack([s["mask"] for s in picked]).to(device)
    batches = [slice(i * args.batch_size, (i + 1) * args.batch_size) for i in range(args.batches)]

    kw = {"separate_dates": True} if args.separate_dates else {}
    model = build_model(args.model, **kw).to(device)
    groups = param_groups(model, args.weight_decay, args.no_decay_1d)
    opt = (torch.optim.AdamW if args.optimizer == "adamw" else torch.optim.Adam)(groups, lr=args.lr)
    sched = (torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=args.steps, pct_start=0.05)
             if args.schedule == "onecycle" else None)
    loss_fn = BCEDiceLoss() if args.dice == "per-crop" else batch_dice_loss
    t0, history = time.time(), []
    for step in range(args.steps):
        sl = batches[step % len(batches)]
        xa, xb, xm = a[sl], b[sl], m[sl]
        if args.augment:
            aug = [augment(*raw[j], np.random.default_rng((args.seed, step, j))) for j in range(sl.start, sl.stop)]
            xa = torch.stack([normalize(t[0]) for t in aug]).to(device)
            xb = torch.stack([normalize(t[1]) for t in aug]).to(device)
            xm = torch.stack([torch.from_numpy(np.ascontiguousarray(t[2]).astype(np.float32)) for t in aug]).to(device)
        model.train()
        loss = loss_fn(model(xa, xb), xm)
        opt.zero_grad()
        loss.backward()
        opt.step()
        if sched:
            sched.step()
        if step % 50 == 0 or step == args.steps - 1:
            history.append({"step": step, "loss": round(loss.item(), 5)})
            print(f"step {step:4d}  loss {loss.item():.5f}", flush=True)

    # Score the same tiles in eval mode (running BatchNorm stats), as evaluation does.
    model.eval()
    metrics = ChangeMetrics()
    logits = []
    with torch.no_grad():
        for sl in batches:
            logit = model(a[sl], b[sl]).cpu()
            logits.append(logit)
            metrics.update(binarize(torch.sigmoid(logit), 0.5), m[sl].cpu() > 0.5)
    lg, y = torch.cat(logits).double(), m.cpu() > 0.5
    gap = (lg[y].mean() - lg[~y].mean()).item()
    gap_std = gap / ((lg[y].var() + lg[~y].var()) / 2).sqrt().item()
    result = {"separate_dates": args.separate_dates, "tiles": len(picked), "split": args.split, "steps": args.steps, "seconds": round(time.time() - t0, 1),
              "changed_pixel_fraction": round(m.mean().item(), 4), "history": history,
              "final_loss": history[-1]["loss"], "train_tiles_metrics": metrics.as_dict(),
              "score_gap": gap, "score_gap_in_pooled_std": gap_std,
              "tile_ids": [[int(t["image_index"]), *t["origin"].tolist()] for t in picked],
              "empty_tile_count": n_empty,
              "settings": {k: getattr(args, k) for k in ("model", "optimizer", "lr", "weight_decay", "no_decay_1d",
                                                         "schedule", "augment", "empty_tiles", "dice", "batches", "batch_size", "seed")}}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(f"final loss {result['final_loss']:.5f}; F1 on the same tiles {metrics.f1:.4f}; IoU {metrics.iou:.4f}; "
          f"score gap {gap:.3f} ({gap_std:.3f} pooled std)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

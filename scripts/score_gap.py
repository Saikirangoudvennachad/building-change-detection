"""Collapse check: do the raw scores (logits) still separate changed from unchanged pixels?

Uses a fixed set of 48 val tiles (seed-0 permutation of the val tiles) and reports the mean logit
on changed and on unchanged pixels, their gap, and the gap in units of the pooled std.
A model that has collapsed to "no change everywhere" has a gap near 0 and no pixel above 0.5.

    uv run python scripts/score_gap.py runs/probes/segformer_b0_lr2e-4/last.pt

Writes <run dir>/score_gap_epoch<N>.json and, if the run dir has an MLflow run, logs the numbers
there at step N. Val only: never reads the test split.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

from bcd import tracking
from bcd.data import LevirCD
from bcd.engine import load_checkpoint

N_TILES = 48
TILE_SEED = 0


def score_gap(checkpoint: Path, data: Path, batch_size: int = 8) -> dict:
    model, ckpt = load_checkpoint(checkpoint, torch.device("cpu"))
    ds = LevirCD(data, "val", train=False)
    idx = torch.randperm(len(ds), generator=torch.Generator().manual_seed(TILE_SEED))[:N_TILES].tolist()
    logits, masks = [], []
    with torch.no_grad():
        for i in range(0, N_TILES, batch_size):
            items = [ds[j] for j in idx[i:i + batch_size]]
            logits.append(model(torch.stack([x["a"] for x in items]), torch.stack([x["b"] for x in items])))
            masks.append(torch.stack([x["mask"] for x in items]) > 0.5)
    lg, y = torch.cat(logits).double(), torch.cat(masks)
    pos, neg = lg[y], lg[~y]
    pooled = ((pos.var() + neg.var()) / 2).sqrt().item()
    gap = (pos.mean() - neg.mean()).item()
    prob = torch.sigmoid(lg)
    return {
        "checkpoint": str(checkpoint), "epoch": ckpt.get("epoch"), "tiles": N_TILES, "tile_seed": TILE_SEED,
        "changed_pixel_fraction": y.double().mean().item(),
        "mean_logit_changed": pos.mean().item(), "mean_logit_unchanged": neg.mean().item(),
        "std_logit_changed": pos.std().item(), "std_logit_unchanged": neg.std().item(),
        "score_gap": gap, "score_gap_in_pooled_std": gap / pooled if pooled > 0 else 0.0,
        "pixels_above_0.5": int((prob > 0.5).sum()), "max_prob": prob.max().item(),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--data", type=Path, default=Path("data/LEVIR-CD"))
    ap.add_argument("--tracking-uri", default=None)
    ap.add_argument("--no-mlflow", action="store_true")
    args = ap.parse_args(argv)
    res = score_gap(args.checkpoint, args.data)
    out = args.checkpoint.parent / f"score_gap_epoch{res['epoch']}.json"
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))
    run_id = None if args.no_mlflow else tracking.run_id_for(args.checkpoint.parent)
    if run_id:
        keys = ("score_gap", "score_gap_in_pooled_std", "mean_logit_changed", "mean_logit_unchanged", "max_prob")
        tracking.log_metrics(run_id, {k: res[k] for k in keys}, step=res["epoch"], uri=args.tracking_uri)
        tracking.log_json_artifact(run_id, out, args.tracking_uri)
    return 0


if __name__ == "__main__":
    sys.exit(main())

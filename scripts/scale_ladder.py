"""Scale ladder: does the model still learn as the fixed training set grows from 16 to 1,024 crops?

The overfit check passes on 16 tiles, but full training (7,120 random crops per epoch) collapses.
This trains on N fixed random training crops (no augmentation), with the same total number of
crops seen for every N (steps x batch size), and tracks, in eval mode:
  - on the N training crops: F1 / precision / recall at 0.5 and the score gap in pooled std
    (mean logit on changed minus unchanged pixels, divided by the pooled std),
  - on a fixed set of 256 val tiles (seed-0 permutation; its first 48 are the score_gap.py set),
  - the first step at which the training score gap reaches 3 pooled std.
The rungs are nested: the 16 crops are the first 16 of the 128, which are the first 128 of the 1,024.

    uv run python scripts/scale_ladder.py --crops 1024 --out runs/scale_ladder/scratch_1024.json

--pretrained-encoder loads ImageNet-pretrained MiT-b0 weights (see scripts/mit_b0_weights.py).
Val only: never reads the test split.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from bcd.data import LevirCD, normalize
from bcd.engine import BCEDiceLoss, pick_device, seed_everything
from bcd.metrics import ChangeMetrics
from bcd.models import build_model

MAX_CROPS = 1024
VAL_CROPS = 256


class Stats:
    """F1/P/R at 0.5 plus the logit score gap, accumulated without keeping every logit."""

    def __init__(self) -> None:
        self.m = ChangeMetrics()
        self.s = {k: torch.zeros(3, dtype=torch.float64) for k in ("pos", "neg")}  # count, sum, sum of squares

    def update(self, logit: torch.Tensor, target: torch.Tensor) -> None:
        logit, y = logit.cpu().double(), target.cpu() > 0.5
        self.m.update(logit > 0, y)  # sigmoid(logit) > 0.5
        for k, sel in (("pos", logit[y]), ("neg", logit[~y])):
            self.s[k] += torch.stack([torch.tensor(float(sel.numel()), dtype=torch.float64), sel.sum(), (sel**2).sum()])

    def result(self) -> dict:
        mean, var = {}, {}
        for k, (n, s1, s2) in self.s.items():
            n = max(n.item(), 1.0)
            mean[k] = s1.item() / n
            var[k] = max(s2.item() / n - mean[k] ** 2, 0.0)
        gap = mean["pos"] - mean["neg"]
        pooled = ((var["pos"] + var["neg"]) / 2) ** 0.5
        d = self.m.as_dict()
        return {
            "f1": d["f1"],
            "precision": d["precision"],
            "recall": d["recall"],
            "score_gap": gap,
            "score_gap_in_pooled_std": gap / pooled if pooled > 0 else 0.0,
            "mean_logit_changed": mean["pos"],
            "mean_logit_unchanged": mean["neg"],
        }


def train_crops(ds: LevirCD, n: int, seed: int) -> list[tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """The first n of MAX_CROPS random (image, position) crops; fixed, no augmentation."""
    rng = np.random.default_rng(seed)
    c, out = ds.crop, []
    for _ in range(MAX_CROPS):
        img = int(rng.integers(len(ds.names)))
        y, x = int(rng.integers(0, ds.h - c + 1)), int(rng.integers(0, ds.w - c + 1))
        out.append((img, y, x))
    return [
        tuple(np.asarray(ds.arrays[k][i, y : y + c, x : x + c]) for k in ("A", "B", "label")) for i, y, x in out[:n]
    ]


def to_batch(items, device):
    a = torch.stack([normalize(t[0]) for t in items]).to(device)
    b = torch.stack([normalize(t[1]) for t in items]).to(device)
    m = torch.stack([torch.from_numpy(t[2].astype(np.float32)) for t in items]).to(device)
    return a, b, m


@torch.no_grad()
def evaluate(model, items, device, bs: int = 32) -> dict:
    model.eval()
    st = Stats()
    for i in range(0, len(items), bs):
        a, b, m = to_batch(items[i : i + bs], device)
        st.update(model(a, b), m)
    return st.result()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", type=Path, default=Path("data/LEVIR-CD"))
    ap.add_argument("--model", default="segformer_b0")
    ap.add_argument("--crops", type=int, required=True, help=f"training crops, at most {MAX_CROPS}")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument(
        "--pretrained-encoder",
        type=Path,
        default=None,
        help="ImageNet MiT-b0 weights (data/pretrained/mit-b0/pytorch_model.bin)",
    )
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    assert 0 < args.crops <= MAX_CROPS

    device = pick_device()
    train_ds = LevirCD(args.data, "train", train=False)
    val_ds = LevirCD(args.data, "val", train=False)
    items = train_crops(train_ds, args.crops, args.seed)
    val_idx = torch.randperm(len(val_ds), generator=torch.Generator().manual_seed(0))[:VAL_CROPS].tolist()
    val_items = []
    for j in val_idx:
        img, tile = divmod(j, val_ds.tiles_per_image)
        y, x = val_ds.tile_origin(tile)
        c = val_ds.crop
        val_items.append(tuple(np.asarray(val_ds.arrays[k][img, y : y + c, x : x + c]) for k in ("A", "B", "label")))

    seed_everything(args.seed)
    model = build_model(args.model).to(device)
    if args.pretrained_encoder:
        sys.path.insert(0, str(Path(__file__).parent))
        from mit_b0_weights import load_into

        model.encoder.to("cpu")
        load_into(model.encoder, args.pretrained_encoder)
        model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    loss_fn = BCEDiceLoss()

    curve, first_pass, t0, last_loss = [], None, time.time(), None
    order, pos, epoch = [], 0, 0
    for step in range(args.steps + 1):
        if step % args.eval_every == 0 or step == args.steps:
            tr, va = evaluate(model, items, device), evaluate(model, val_items, device)
            curve.append({"step": step, "last_train_loss": last_loss, "train": tr, "val": va})
            if first_pass is None and tr["score_gap_in_pooled_std"] >= 3:
                first_pass = step
            print(
                f"step {step:5d}  train gap {tr['score_gap_in_pooled_std']:6.3f} F1 {tr['f1']:.4f}  "
                f"val gap {va['score_gap_in_pooled_std']:6.3f} F1 {va['f1']:.4f}  ({time.time() - t0:.0f}s)",
                flush=True,
            )
        if step == args.steps:
            break
        batch = []
        while len(batch) < args.batch_size:  # walk shuffled passes over the fixed crops
            if pos >= len(order):
                order = torch.randperm(
                    len(items), generator=torch.Generator().manual_seed(args.seed * 100_003 + epoch)
                ).tolist()
                pos, epoch = 0, epoch + 1
            batch.append(items[order[pos]])
            pos += 1
        a, b, m = to_batch(batch, device)
        model.train()
        loss = loss_fn(model(a, b), m)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        last_loss = loss.item()

    result = {
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "crops_seen": args.steps * args.batch_size,
        "passes_over_crops": args.steps * args.batch_size / args.crops,
        "train_changed_pixel_fraction": float(np.mean([(t[2] > 0).mean() for t in items])),
        "train_empty_crop_fraction": float(np.mean([not t[2].any() for t in items])),
        "final_loss": last_loss,
        "final_train": curve[-1]["train"],
        "final_val": curve[-1]["val"],
        "first_step_train_gap_ge_3": first_pass,
        "seconds": round(time.time() - t0, 1),
        "curve": curve,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    f, v = result["final_train"], result["final_val"]
    print(
        f"done: train F1 {f['f1']:.4f} gap {f['score_gap_in_pooled_std']:.3f}; val F1 {v['f1']:.4f} "
        f"gap {v['score_gap_in_pooled_std']:.3f}; first step train gap>=3: {first_pass}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Train a change-detection model on LEVIR-CD.

Selects the checkpoint with the best F1 on the official validation split.
The test split is never touched here; use bcd.evaluate for that.

    uv run python -m bcd.train --model siamese_unet --epochs 40 --out runs/siamese_unet
"""

from __future__ import annotations

import argparse
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from .data import LevirCD
from .engine import BCEDiceLoss, evaluate, pick_device, save_checkpoint, seed_everything
from .models import build_model, count_parameters


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="Train on LEVIR-CD")
    ap.add_argument("--data", type=Path, default=Path("data/LEVIR-CD"))
    ap.add_argument("--model", default="siamese_unet")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--crop", type=int, default=256)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--resume", action="store_true", help="continue from <out>/last.pt if it exists")
    ap.add_argument("--stop-after", type=int, default=0, help="debug: stop after this epoch (simulates an interruption)")
    ap.add_argument("--limit-images", type=int, default=0, help="debug: use only the first N train/val images")
    return ap.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    seed_everything(args.seed)
    device = pick_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    train_ds = LevirCD(args.data, "train", train=True, crop=args.crop, seed=args.seed)
    val_ds = LevirCD(args.data, "val", train=False, crop=args.crop)
    train_set, val_set = train_ds, val_ds
    if args.limit_images:
        train_set = Subset(train_ds, range(args.limit_images * train_ds.samples_per_image))
        val_set = Subset(val_ds, range(args.limit_images * val_ds.tiles_per_image))

    loader_kw = {"num_workers": args.workers, "persistent_workers": False}
    val_loader = DataLoader(val_set, batch_size=args.batch_size, shuffle=False, **loader_kw)

    model_kwargs: dict = {}
    model = build_model(args.model, **model_kwargs).to(device)
    n_params = count_parameters(model)
    criterion = BCEDiceLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = -(-len(train_set) // args.batch_size)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=args.lr, total_steps=args.epochs * steps_per_epoch, pct_start=0.05
    )

    config = {
        **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "device": str(device),
        "params": n_params,
        "train_samples_per_epoch": len(train_set),
        "val_tiles": len(val_set),
        "git_commit": git_commit(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "command": " ".join([Path(sys.executable).name, "-m", "bcd.train", *(argv or sys.argv[1:])]),
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config, indent=2))

    best_f1, start_epoch, log_path = -1.0, 0, args.out / "metrics.jsonl"
    last_path = args.out / "last.pt"
    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, best_f1 = state["epoch"], state["best_f1"]
        # keep the log consistent with the checkpoint we resume from
        kept = [line for line in log_path.read_text().splitlines() if json.loads(line)["epoch"] <= start_epoch]
        log_path.write_text("".join(line + "\n" for line in kept))
        print(f"resumed from {last_path} at epoch {start_epoch}, best val F1 so far {best_f1:.4f}", flush=True)
    else:
        log_path.write_text("")

    for epoch in range(start_epoch, args.epochs):
        train_ds.set_epoch(epoch)
        # shuffle order depends only on (seed, epoch), so a resumed run sees the same batches
        shuffle_gen = torch.Generator().manual_seed(args.seed * 100_003 + epoch)
        train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, drop_last=True,
                                  generator=shuffle_gen, **loader_kw)
        model.train()
        t0, total, n = time.time(), 0.0, 0
        for batch in train_loader:
            a, b, m = batch["a"].to(device), batch["b"].to(device), batch["mask"].to(device)
            loss = criterion(model(a, b), m)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total += loss.item() * a.shape[0]
            n += a.shape[0]
        train_time = time.time() - t0

        val = evaluate(model, val_loader, device, args.threshold).as_dict()
        record = {"epoch": epoch + 1, "train_loss": total / max(n, 1), "train_seconds": round(train_time, 1),
                  "lr": scheduler.get_last_lr()[0], **{f"val_{k}": v for k, v in val.items()}}
        with log_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"epoch {epoch + 1:3d}/{args.epochs}  loss {record['train_loss']:.4f}  "
              f"val F1 {val['f1']:.4f}  IoU {val['iou']:.4f}  P {val['precision']:.4f}  R {val['recall']:.4f}  "
              f"({train_time:.0f}s)", flush=True)

        extra = {"epoch": epoch + 1, "val": val, "config": config}
        if val["f1"] > best_f1:
            best_f1 = val["f1"]
            save_checkpoint(args.out / "best.pt", model, args.model, model_kwargs, extra)
        save_checkpoint(last_path, model, args.model, model_kwargs,
                        {**extra, "best_f1": best_f1, "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict()})
        if args.stop_after and epoch + 1 >= args.stop_after:
            print(f"stopping after epoch {epoch + 1} (--stop-after)")
            return 0

    print(f"best val F1 {best_f1:.4f}; checkpoint {args.out / 'best.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

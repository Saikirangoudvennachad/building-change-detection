"""Train a change-detection model on LEVIR-CD.

Selects the checkpoint with the best F1 on the official validation split (at --threshold). With --val-extra,
the extra validation sets (e.g. the degraded copies from scripts/robustness.py) are scored every epoch too, and
the checkpoint with the best MEAN F1 over the clean and extra val sets is kept.
The test split is never touched here; use bcd.evaluate for that.

    uv run python -m bcd.train --model siamese_unet --epochs 40 --out runs/siamese_unet
"""

from __future__ import annotations

import argparse
import json
import platform
import signal
import subprocess
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset

from . import pretrained, tracking
from .data import LevirCD, RobustAug
from .engine import BCEDiceLoss, evaluate, pick_device, rng_state, save_checkpoint, seed_everything, set_rng_state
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
    ap.add_argument("--pretrained-encoder", type=Path, default=None,
                    help="initialise the segformer_b0 encoder from the pinned ImageNet MiT-b0 file (sha256-checked; "
                         "see bcd.pretrained). Ignored on --resume once last.pt exists.")
    ap.add_argument("--tracking-uri", default=None, help=f"MLflow store (default {tracking.DEFAULT_URI})")
    ap.add_argument("--no-mlflow", action="store_true", help="do not log to MLflow")
    ap.add_argument("--tag", action="append", default=[], metavar="NAME[=VALUE]",
                    help="extra MLflow tag for a new run, e.g. --tag probe (repeatable)")
    ap.add_argument("--limit-images", type=int, default=0, help="debug: use only the first N train/val images")
    ap.add_argument("--robust-aug", action="store_true",
                    help="replace the photometric jitter with bcd.data.RobustAug (photometric + blur)")
    ap.add_argument("--val-extra", action="append", default=[], metavar="NAME=ROOT",
                    help="extra val set scored every epoch; best.pt = best mean F1 over clean + extras (repeatable)")
    return ap.parse_args(argv)


class Stopped(KeyboardInterrupt):
    """Raised from a SIGTERM/SIGHUP handler so the MLflow run is closed as KILLED, like Ctrl-C."""


def _raise_stopped(signum, _frame):
    raise Stopped(f"stopped by signal {signal.Signals(signum).name}")


def parse_tags(raw: list[str]) -> dict[str, str]:
    return dict(t.split("=", 1) if "=" in t else (t, "true") for t in raw)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    for sig in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(sig, _raise_stopped)
    seed_everything(args.seed)
    device = pick_device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)

    robust = RobustAug() if args.robust_aug else None
    train_ds = LevirCD(args.data, "train", train=True, crop=args.crop, seed=args.seed, robust_aug=robust)
    val_roots = {"clean": args.data, **dict(v.split("=", 1) for v in args.val_extra)}
    loader_kw = {"num_workers": args.workers, "persistent_workers": False}
    val_loaders = {}
    train_set = train_ds
    if args.limit_images:
        train_set = Subset(train_ds, range(args.limit_images * train_ds.samples_per_image))
    for name, root in val_roots.items():
        vds = LevirCD(root, "val", train=False, crop=args.crop)
        vset = Subset(vds, range(args.limit_images * vds.tiles_per_image)) if args.limit_images else vds
        val_loaders[name] = DataLoader(vset, batch_size=args.batch_size, shuffle=False, **loader_kw)
    val_set = val_loaders["clean"].dataset

    model_kwargs: dict = {}
    model = build_model(args.model, **model_kwargs)
    pretrained_sha = None
    if args.pretrained_encoder:
        if args.model != "segformer_b0":
            raise SystemExit("--pretrained-encoder only applies to segformer_b0")
        pretrained.load_into(model.encoder, args.pretrained_encoder)  # checks sha256 first
        pretrained_sha = pretrained.SHA256
    model = model.to(device)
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
        "pretrained_encoder_sha256": pretrained_sha,
        "train_samples_per_epoch": len(train_set),
        "val_tiles": len(val_set),
        "val_sets": {k: str(v) for k, v in val_roots.items()},
        "checkpoint_rule": ("max val F1 at --threshold" if len(val_roots) == 1 else
                            "max mean val F1 at --threshold over: " + ", ".join(val_roots)),
        "robust_aug": robust.as_dict() if robust else None,
        "git_commit": git_commit(),
        "torch": torch.__version__,
        "python": platform.python_version(),
        "command": " ".join([Path(sys.executable).name, "-m", "bcd.train", *(argv or sys.argv[1:])]),
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2))
    print(json.dumps(config, indent=2))

    run_id = None if args.no_mlflow else tracking.start_run(args.out, config, args.tracking_uri, resume=args.resume,
                                                       tags=parse_tags(args.tag))
    try:
        return _train_loop(args, config, model, model_kwargs, criterion, optimizer, scheduler,
                           train_ds, train_set, val_loaders, device, run_id)
    except BaseException as exc:
        if run_id:
            tracking.end_run(run_id, "KILLED" if isinstance(exc, KeyboardInterrupt) else "FAILED", args.tracking_uri)
        raise


def _train_loop(args, config, model, model_kwargs, criterion, optimizer, scheduler,
                train_ds, train_set, val_loaders, device, run_id) -> int:
    loader_kw = {"num_workers": args.workers, "persistent_workers": False}
    best_f1, start_epoch, log_path = -1.0, 0, args.out / "metrics.jsonl"
    last_path = args.out / "last.pt"
    if args.resume and last_path.exists():
        state = torch.load(last_path, map_location="cpu", weights_only=False)
        model.load_state_dict(state["state_dict"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_epoch, best_f1 = state["epoch"], state["best_f1"]
        if "rng" in state:
            set_rng_state(state["rng"])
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

        vals = {name: evaluate(model, loader, device, args.threshold).as_dict() for name, loader in val_loaders.items()}
        val = vals["clean"]
        select = sum(v["f1"] for v in vals.values()) / len(vals)
        record = {"epoch": epoch + 1, "train_loss": total / max(n, 1), "train_seconds": round(train_time, 1),
                  "lr": scheduler.get_last_lr()[0], **{f"val_{k}": v for k, v in val.items()}}
        if len(vals) > 1:
            record.update({f"val_{name}_f1": v["f1"] for name, v in vals.items() if name != "clean"})
            record["val_mean_f1"] = select
        with log_path.open("a") as f:
            f.write(json.dumps(record) + "\n")
        if run_id:
            tracking.log_metrics(run_id, tracking.epoch_metrics(record), step=epoch + 1, uri=args.tracking_uri)
        print(f"epoch {epoch + 1:3d}/{args.epochs}  loss {record['train_loss']:.4f}  "
              f"val F1 {val['f1']:.4f}  IoU {val['iou']:.4f}  P {val['precision']:.4f}  R {val['recall']:.4f}  "
              + (f"  mean F1 {select:.4f} " + " ".join(f"{k} {v['f1']:.3f}" for k, v in vals.items() if k != "clean")
                 if len(vals) > 1 else "") + f"  ({train_time:.0f}s)", flush=True)

        extra = {"epoch": epoch + 1, "val": val, "val_sets": vals, "config": config}
        if select > best_f1:
            best_f1 = select
            save_checkpoint(args.out / "best.pt", model, args.model, model_kwargs, extra)
        save_checkpoint(last_path, model, args.model, model_kwargs,
                        {**extra, "best_f1": best_f1, "optimizer": optimizer.state_dict(),
                         "scheduler": scheduler.state_dict(), "rng": rng_state()})
        if args.stop_after and epoch + 1 >= args.stop_after:
            print(f"stopping after epoch {epoch + 1} (--stop-after)")
            if run_id:
                # a planned stop (probe or test), not a crash: close the run cleanly and say where it stopped
                tracking.set_tags(run_id, {"stopped_after_epoch": str(epoch + 1)}, args.tracking_uri)
                tracking.end_run(run_id, "FINISHED", args.tracking_uri)
            return 0

    if run_id:
        records = [json.loads(x) for x in log_path.read_text().splitlines()]
        tracking.log_metrics(run_id, {"train_seconds_total": sum(r["train_seconds"] for r in records),
                                      "best_val_f1_at_0.5": best_f1}, uri=args.tracking_uri)
        tracking.log_json_artifact(run_id, args.out / "config.json", args.tracking_uri)
        tracking.end_run(run_id, uri=args.tracking_uri)
    print(f"best val F1 {best_f1:.4f}; checkpoint {args.out / 'best.pt'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Labelled robustness benchmark: LEVIR-CD val and test with the fixed NAIP-like degradations (bcd.degrade).

    uv run python scripts/robustness.py histmatch-val   # step 1 rule: clean val F1 with and without --match-histogram
    uv run python scripts/robustness.py build           # data/LEVIR-CD-degraded/<kind>/{val,test} (gitignored)
    uv run python scripts/robustness.py score --checkpoint runs/<model>/best.pt   # degraded TEST, once per model
    uv run python scripts/robustness.py table           # the robustness table from exports/robustness/
    uv run python scripts/robustness.py aug-coverage    # RobustAug crop statistics vs NAIP crop statistics

Degraded copies are PNGs with the original labels (symlinked). Scoring calls bcd.evaluate with the model's own
val-selected threshold.json, so nothing about the test sets feeds back into any choice.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from bcd.degrade import BLUR_SIGMA, KINDS, degrade
from bcd.histmatch import histmatch

CLEAN = Path("data/LEVIR-CD")
DEGRADED = Path("data/LEVIR-CD-degraded")
OUT = Path("exports/robustness")


def rgb(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def histmatch_val(args) -> None:
    from bcd.infer import Predictor

    p = Predictor(args.model)
    split = CLEAN / "val"
    names = sorted(f.name for f in (split / "A").iterdir() if f.suffix == ".png")
    res = {"model_version": p.version, "threshold": p.threshold, "split": "val", "rows": {}}
    for mode in ("off", "on"):
        tp = fp = fn = 0
        for n in names:
            a, b = rgb(split / "A" / n), rgb(split / "B" / n)
            lab = rgb(split / "label" / n)[..., 0] > 0
            if mode == "on":
                a, b = histmatch(a), histmatch(b)
            m = p.predict(a, b).mask
            tp, fp, fn = tp + int((m & lab).sum()), fp + int((m & ~lab).sum()), fn + int((~m & lab).sum())
        res["rows"][mode] = {"tp": tp, "fp": fp, "fn": fn, "f1": round(2 * tp / (2 * tp + fp + fn), 4)}
    res["f1_change"] = round(res["rows"]["on"]["f1"] - res["rows"]["off"]["f1"], 4)
    res["default_rule"] = "default on only if |F1 change| < 0.002"
    res["default"] = abs(res["f1_change"]) < 0.002
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "histmatch_val.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


def build(args) -> None:
    for kind in KINDS:
        for split in ("val", "test"):
            src, dst = CLEAN / split, DEGRADED / kind / split
            for sub in ("A", "B"):
                (dst / sub).mkdir(parents=True, exist_ok=True)
                for f in sorted((src / sub).glob("*.png")):
                    out = dst / sub / f.name
                    if not out.exists():
                        Image.fromarray(degrade(rgb(f), kind)).save(out)
            label = dst / "label"
            if not label.exists():
                os.symlink((src / "label").resolve(), label)
            print(kind, split, len(list((dst / "A").glob("*.png"))), flush=True)
    (DEGRADED / "parameters.json").write_text(json.dumps(
        {"kinds": list(KINDS), "blur_sigma_px": BLUR_SIGMA, "colour_target": "bcd/assets/naip_demo_histogram.json",
         "both": "colour, then blur"}, indent=2) + "\n")


def score(args) -> None:
    ck = Path(args.checkpoint)
    name = ck.parent.name if ck.suffix == ".pt" else f"{ck.parent.parent.name}_{ck.parent.name}"
    OUT.mkdir(parents=True, exist_ok=True)
    for kind in args.kinds:
        root = CLEAN if kind == "clean" else DEGRADED / kind
        out = OUT / f"{name}_{kind}_test.json"
        if out.exists():
            print(f"{out} exists: test already scored for this model and set; not scoring again")
            continue
        cmd = [sys.executable, "-m", "bcd.evaluate", "--checkpoint", str(ck), "--data", str(root), "--split", "test",
               "--no-mlflow", "--out", str(out), *(["--device", args.device] if args.device else [])]
        print(" ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)


def table(args) -> None:
    rows = {}
    for f in sorted(OUT.glob("*_test.json")):
        model, kind = f.stem.rsplit("_", 2)[0], f.stem.rsplit("_", 2)[1]
        r = json.loads(f.read_text())
        rows.setdefault(model, {})[kind] = r
    print("| Model | Threshold (val) | " + " | ".join(f"Test F1, {k}" for k in ("clean", *KINDS)) + " |")
    print("|---|---|" + "---|" * (1 + len(KINDS)))
    for model, ks in rows.items():
        thr = next(iter(ks.values()))["threshold"]
        cells = [f"{ks[k]['f1']:.4f}" if k in ks else "—" for k in ("clean", *KINDS)]
        print(f"| {model} | {thr} | " + " | ".join(cells) + " |")
    (OUT / "table.json").write_text(json.dumps(
        {m: {k: {x: v[x] for x in ("f1", "iou", "precision", "recall", "threshold", "checkpoint")} for k, v in ks.items()}
         for m, ks in rows.items()}, indent=2) + "\n")


def crop_stats(img: np.ndarray) -> tuple[float, float, float]:
    """Luma median, luma std and contrast-normalised sharpness of an HWC uint8 crop."""
    y = img.astype(np.float32) @ np.array([0.299, 0.587, 0.114], np.float32)
    sharp = (np.abs(np.diff(y, axis=1)).mean() + np.abs(np.diff(y, axis=0)).mean()) / 2
    return float(np.median(y)), float(y.std()), float(sharp / max(y.std(), 1e-6))


def aug_coverage(args) -> None:
    """2,000 augmented 256 px train crops (seed 0) vs every 256 px crop of the six NAIP demo images."""
    import rasterio

    from bcd.data import LevirCD, RobustAug

    def pct(v):
        return [round(float(x), 3) for x in np.percentile(v, [5, 50, 95])]

    ds = LevirCD(CLEAN, "train", train=False)
    rng = np.random.default_rng(0)
    aug = RobustAug()
    plain, augd = [], []
    for _ in range(2000):
        i, t = int(rng.integers(len(ds.names))), int(rng.integers(ds.tiles_per_image))
        y0, x0 = ds.tile_origin(t)
        crop = np.asarray(ds.arrays["A"][i, y0:y0 + 256, x0:x0 + 256])
        plain.append(crop_stats(crop))
        augd.append(crop_stats(aug(crop, rng)))
    naip = []
    for f in sorted(Path("exports/naip").glob("*/*.tif")):
        if f.stem not in ("before", "after"):
            continue
        with rasterio.open(f) as d:
            img = d.read().transpose(1, 2, 0)
        for y0 in range(0, img.shape[0] - 255, 256):
            for x0 in range(0, img.shape[1] - 255, 256):
                naip.append(crop_stats(img[y0:y0 + 256, x0:x0 + 256]))
    plain, augd, naip = map(np.array, (plain, augd, naip))
    res = {"aug": RobustAug().as_dict(), "percentiles": "5 / 50 / 95, per 256 px crop"}
    for name, arr in (("levir_train_plain", plain), ("levir_train_robust_aug", augd), ("naip_demo_crops", naip)):
        res[name] = {"crops": len(arr), "luma_median": pct(arr[:, 0]), "luma_std": pct(arr[:, 1]),
                     "sharpness_per_std": pct(arr[:, 2])}
    for k, j in (("luma_median", 0), ("luma_std", 1), ("sharpness_per_std", 2)):
        lo, hi = np.percentile(augd[:, j], [1, 99])
        res[f"share_of_naip_crops_inside_aug_1_99_range_{k}"] = round(float(((naip[:, j] >= lo) & (naip[:, j] <= hi)).mean()), 3)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "aug_coverage.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["histmatch-val", "build", "score", "table", "aug-coverage"])
    ap.add_argument("--model", default="exports/siamese_unet/int8_static/model.onnx", help="histmatch-val: ONNX model")
    ap.add_argument("--checkpoint", help="score: best.pt or model.onnx (threshold.json next to it)")
    ap.add_argument("--kinds", nargs="+", default=list(KINDS), help="score: clean and/or degradation kinds")
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    {"histmatch-val": histmatch_val, "build": build, "score": score, "table": table,
     "aug-coverage": aug_coverage}[args.step](args)


if __name__ == "__main__":
    main()

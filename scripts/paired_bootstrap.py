"""Paired bootstrap of the test F1 difference between two models, resampling test images.

Both inputs are bcd.evaluate outputs written with --per-image (same split, same image order). Each resample
draws the test images with replacement, sums tp/fp/fn over the drawn images for each model (pooled F1, as in
the main results), and records F1(a) - F1(b). The same draw is used for both models (paired).

    uv run python -m bcd.evaluate --checkpoint runs/siamese_unet/best.pt --per-image --no-mlflow \\
        --out runs/siamese_unet/eval_test_per_image.json
    uv run python -m bcd.evaluate --checkpoint runs/segformer_b0/best.pt --per-image --no-mlflow \\
        --out runs/segformer_b0/eval_test_per_image.json
    uv run python scripts/paired_bootstrap.py runs/siamese_unet/eval_test_per_image.json \\
        runs/segformer_b0/eval_test_per_image.json --out runs/bootstrap_unet_vs_segformer.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np


def counts(result: dict) -> tuple[list[str], np.ndarray]:
    rows = result["per_image"]
    return [r["name"] for r in rows], np.array([[r["tp"], r["fp"], r["fn"]] for r in rows], dtype=np.int64)


def pooled_f1(c: np.ndarray) -> np.ndarray:
    """c: (..., 3) summed tp/fp/fn -> F1."""
    tp, fp, fn = c[..., 0], c[..., 1], c[..., 2]
    den = 2 * tp + fp + fn
    return np.where(den > 0, 2 * tp / np.maximum(den, 1), 0.0)


def paired_bootstrap(a: np.ndarray, b: np.ndarray, n: int = 10_000, seed: int = 42) -> np.ndarray:
    """F1(a) - F1(b) on n paired resamples of the images (rows)."""
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(a), size=(n, len(a)))
    # sum counts per resample via bincount weights, in chunks to keep memory small
    diffs = np.empty(n)
    for s in range(0, n, 1000):
        block = idx[s:s + 1000]
        w = np.stack([np.bincount(row, minlength=len(a)) for row in block])  # (k, images) draw counts
        diffs[s:s + len(block)] = pooled_f1(w @ a) - pooled_f1(w @ b)
    return diffs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("a", type=Path, help="per-image eval JSON of model A")
    ap.add_argument("b", type=Path, help="per-image eval JSON of model B")
    ap.add_argument("--resamples", type=int, default=10_000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)

    ra, rb = json.loads(args.a.read_text()), json.loads(args.b.read_text())
    names_a, ca = counts(ra)
    names_b, cb = counts(rb)
    if names_a != names_b:
        raise SystemExit("the two files do not cover the same images in the same order")
    observed = float(pooled_f1(ca.sum(0)) - pooled_f1(cb.sum(0)))
    diffs = paired_bootstrap(ca, cb, args.resamples, args.seed)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    result = {
        "a": {"file": str(args.a), "model": ra["model"], "threshold": ra["threshold"], "f1": float(pooled_f1(ca.sum(0)))},
        "b": {"file": str(args.b), "model": rb["model"], "threshold": rb["threshold"], "f1": float(pooled_f1(cb.sum(0)))},
        "images": len(names_a),
        "resamples": args.resamples,
        "seed": args.seed,
        "observed_diff_a_minus_b": observed,
        "bootstrap_mean_diff": float(diffs.mean()),
        "ci95_percentile": [float(lo), float(hi)],
        "fraction_diff_le_0": float((diffs <= 0).mean()),
        "interval_includes_0": bool(lo <= 0 <= hi),
    }
    if args.out:
        args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

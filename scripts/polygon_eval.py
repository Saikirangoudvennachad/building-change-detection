"""Tune the mask -> polygon cleanup on val, then score test once.

    uv run python scripts/polygon_eval.py tune  --model exports/siamese_unet/int8_static/model.onnx
    uv run python scripts/polygon_eval.py test  --model exports/siamese_unet/int8_static/model.onnx

Predicted masks come from bcd.infer (onnxruntime CPU, the model's val-selected threshold) and are cached in
--out. Ground-truth buildings are the 4-connected components of the LEVIR-CD label mask (touching buildings
in a label therefore count as one). A predicted building is a polygon; it matches a ground-truth building at
IoU >= 0.5 (pixel IoU of the rasterised polygon), one-to-one.

tune: grid over close_px x min_area_px x max_hole_px x simplify_px on the 64 val pairs. Selection rule:
the fewest median vertices per building among settings whose val building F1 is within TOLERANCE (0.005) of
the best setting's AND whose val pixel F1 is within TOLERANCE of the raw mask's; ties -> higher building F1.
Two earlier rules were tried on val and replaced before any test scoring (recorded in params.json):
  1. highest building F1 rounded to 3 decimals, then fewer vertices -> simplify 0.5, median 74 vertices
     (almost no simplification, decided by where the rounding fell);
  2. fewest vertices within 0.005 of the best building F1 -> simplify 2.0 at the edge of the grid, with
     val pixel F1 0.0061 below the raw mask (pixel fidelity was not constrained).
Writes <out>/val_grid.json and <out>/params.json.

test: reads <out>/params.json and scores the 128 test pairs once, next to the raw mask (pixel metrics of the
mask, buildings = its 4-connected components). Writes <out>/test.json.
"""

from __future__ import annotations

import argparse
import itertools
import json
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from bcd.infer import Predictor, load_rgb
from bcd.polygons import CleanupParams, components, mask_to_polygons, match_buildings, rasterize

TOLERANCE = 0.005
GRID = {
    "close_px": [0, 3, 5, 7],
    "min_area_px": [0, 16, 32, 64, 128, 192, 256, 384],
    "max_hole_px": [0, 32, 128],
    "simplify_px": [0.5, 1.0, 1.5, 2.0, 2.5, 3.0],
}


def predict_split(model: Path, data: Path, split: str, cache: Path) -> dict[str, np.ndarray]:
    if cache.exists():
        z = np.load(cache)
        return {"names": list(z["names"]), "pred": z["pred"], "gt": z["gt"], "threshold": float(z["threshold"])}
    p = Predictor(model)
    d = data / split
    names = sorted(f.name for f in (d / "A").iterdir() if f.suffix == ".png")
    pred = np.stack([p.predict(load_rgb(d / "A" / n), load_rgb(d / "B" / n)).mask for n in names])
    gt = np.stack([load_rgb(d / "label" / n)[..., 0] > 127 for n in names])
    np.savez_compressed(cache, names=names, pred=pred, gt=gt, threshold=p.threshold)
    return {"names": names, "pred": pred, "gt": gt, "threshold": p.threshold}


def score_image(args: tuple) -> list[dict]:
    """All simplify tolerances for one cleanup setting on one image: raw counts per tolerance."""
    pred, gt, base, tolerances = args
    gt_inst = components(gt)[1]
    out = []
    for tol in tolerances:
        p = CleanupParams(**base, simplify_px=tol)
        polys, st = mask_to_polygons(pred, p)
        inst = rasterize(polys, pred.shape, labels=True)
        m = inst > 0
        out.append({
            "tp": int((m & gt).sum()), "fp": int((m & ~gt).sum()), "fn": int((~m & gt).sum()),
            **{f"b_{k}": v for k, v in match_buildings(inst, gt_inst).items()},
            "vb": st.vertices_before, "va": st.vertices_after,
            "traced": st.traced, "inv_b": st.invalid_before_repair, "inv_a": st.invalid_after_repair,
        })
    return out


def f1(tp: int, fp: int, fn: int) -> float:
    return 2 * tp / max(2 * tp + fp + fn, 1)


def iou(tp: int, fp: int, fn: int) -> float:
    return tp / max(tp + fp + fn, 1)


def summarise(rows: list[dict]) -> dict:
    s = {k: sum(r[k] for r in rows) for k in ("tp", "fp", "fn", "b_tp", "b_fp", "b_fn", "traced", "inv_b", "inv_a")}
    vb = [v for r in rows for v in r["vb"]]
    va = [v for r in rows for v in r["va"]]
    return {
        "pixel_f1": f1(s["tp"], s["fp"], s["fn"]), "pixel_iou": iou(s["tp"], s["fp"], s["fn"]),
        "pixel_counts": {k: s[k] for k in ("tp", "fp", "fn")},
        "building_precision": s["b_tp"] / max(s["b_tp"] + s["b_fp"], 1),
        "building_recall": s["b_tp"] / max(s["b_tp"] + s["b_fn"], 1),
        "building_f1": f1(s["b_tp"], s["b_fp"], s["b_fn"]),
        "building_counts": {"tp": s["b_tp"], "fp": s["b_fp"], "fn": s["b_fn"]},
        "median_vertices_before_simplify": float(np.median(vb)) if vb else 0.0,
        "median_vertices_after_simplify": float(np.median(va)) if va else 0.0,
        "polygons_traced": s["traced"],
        "invalid_share_before_repair": s["inv_b"] / max(s["traced"], 1),
        "invalid_share_after_repair": s["inv_a"] / max(s["traced"], 1),
        "invalid_before_repair": s["inv_b"], "invalid_after_repair": s["inv_a"],
    }


def run_grid(pred: np.ndarray, gt: np.ndarray, bases: list[dict], tolerances: list[float], workers: int) -> list[dict]:
    results = []
    with ProcessPoolExecutor(workers) as ex:
        for base in bases:
            per_image = list(ex.map(score_image, [(p, g, base, tolerances) for p, g in zip(pred, gt)]))
            for j, tol in enumerate(tolerances):
                results.append({"params": {**base, "simplify_px": tol}, **summarise([r[j] for r in per_image])})
    return results


def raw_baseline(pred: np.ndarray, gt: np.ndarray) -> dict:
    tp = fp = fn = btp = bfp = bfn = 0
    for p, g in zip(pred, gt):
        tp += int((p & g).sum())
        fp += int((p & ~g).sum())
        fn += int((~p & g).sum())
        b = match_buildings(components(p)[1], components(g)[1])
        btp, bfp, bfn = btp + b["tp"], bfp + b["fp"], bfn + b["fn"]
    return {"pixel_f1": f1(tp, fp, fn), "pixel_iou": iou(tp, fp, fn), "pixel_counts": {"tp": tp, "fp": fp, "fn": fn},
            "building_precision": btp / max(btp + bfp, 1), "building_recall": btp / max(btp + bfn, 1),
            "building_f1": f1(btp, bfp, bfn), "building_counts": {"tp": btp, "fp": bfp, "fn": bfn}}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=["tune", "test"])
    ap.add_argument("--model", type=Path, default=Path("exports/siamese_unet/int8_static/model.onnx"))
    ap.add_argument("--data", type=Path, default=Path("data/LEVIR-CD"))
    ap.add_argument("--out", type=Path, default=Path("exports/polygons"))
    ap.add_argument("--workers", type=int, default=min(8, os.cpu_count() or 1))
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    if args.stage == "tune":
        d = predict_split(args.model, args.data, "val", args.out / "val_masks.npz")
        keys = ["close_px", "min_area_px", "max_hole_px"]
        bases = [dict(zip(keys, v)) for v in itertools.product(*(GRID[k] for k in keys))]
        grid = run_grid(d["pred"], d["gt"], bases, GRID["simplify_px"], args.workers)
        top = max(r["building_f1"] for r in grid)
        raw = raw_baseline(d["pred"], d["gt"])
        near = [r for r in grid if r["building_f1"] >= top - TOLERANCE
                and r["pixel_f1"] >= raw["pixel_f1"] - TOLERANCE]
        best = min(near, key=lambda r: (r["median_vertices_after_simplify"], -r["building_f1"]))
        (args.out / "val_grid.json").write_text(json.dumps(
            {"model": str(args.model), "threshold": d["threshold"], "split": "val", "pairs": len(d["names"]),
             "grid": GRID, "raw_mask": raw, "results": grid}, indent=1))
        (args.out / "params.json").write_text(json.dumps(
            {"selected_on": "val",
             "rule": f"fewest median vertices among settings with val building F1 >= {top:.4f} - {TOLERANCE} "
                     f"and val pixel F1 >= raw-mask {raw['pixel_f1']:.4f} - {TOLERANCE}; ties -> higher building F1",
             "earlier_rules_replaced_on_val_before_test": [
                 ("1: max round(building_f1, 3), then fewer median vertices -> close 0, min_area 128, max_hole 128,"
                  " simplify 0.5 (median 74 vertices)"),
                 ("2: fewest median vertices within 0.005 of the best building F1 -> close 0, min_area 256,"
                  " max_hole 0, simplify 2.0 (grid edge; val pixel F1 0.8660 vs raw 0.8721)")],
             "params": best["params"], "val": {k: v for k, v in best.items() if k != "params"}}, indent=2))
        print(json.dumps(best, indent=2))
    else:
        sel = json.loads((args.out / "params.json").read_text())
        d = predict_split(args.model, args.data, "test", args.out / "test_masks.npz")
        params = sel["params"]
        polys = run_grid(d["pred"], d["gt"], [{k: v for k, v in params.items() if k != "simplify_px"}],
                         [params["simplify_px"]], args.workers)[0]
        result = {"model": str(args.model), "threshold": d["threshold"], "split": "test", "pairs": len(d["names"]),
                  "params": params, "params_source": str(args.out / "params.json"),
                  "raw_mask": raw_baseline(d["pred"], d["gt"]), "polygons": polys}
        (args.out / "test.json").write_text(json.dumps(result, indent=2))
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()


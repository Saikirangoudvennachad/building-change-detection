"""Why does the U-Net find almost nothing on NAIP? Diagnostics without retraining.

    uv run python scripts/naip_diagnose.py stats       # input statistics: LEVIR-CD train vs the NAIP areas
    uv run python scripts/naip_diagnose.py variants    # histogram-matched copies + nearest / cubic / native-0.6 m refetches
    uv run python scripts/naip_diagnose.py run         # both INT8 static models on every variant
    uv run python scripts/naip_diagnose.py logits      # U-Net logits: before = after vs real pairs (NAIP, LEVIR-CD val)
    uv run python scripts/naip_diagnose.py features    # U-Net encoder activations and |f(before) - f(after)| per scale
    uv run python scripts/naip_diagnose.py degrade     # LEVIR-CD val made NAIP-like (contrast, blur): val F1 of the U-Net
    uv run python scripts/naip_diagnose.py figures     # histogram plot + overlay strips -> docs/diagnosis/

Statistics are of the uint8 RGB the model is given (after resampling to 0.5 m) and of the normalised input
((x / 255 - ImageNet mean) / ImageNet std, as in bcd.infer). Brightness is luma Y = 0.299 R + 0.587 G + 0.114 B.
Sharpness is the mean absolute difference between horizontally and vertically adjacent luma values; since that
also grows with contrast, it is also given divided by the luma standard deviation (contrast-normalised).

Histogram matching (classic histogram specification, per channel, each image on its own): the reference is the
pooled 256-bin histogram of every LEVIR-CD train pixel (A and B images together, 445 pairs); each NAIP image's
channel CDF is mapped to the reference CDF with a lookup table, LUT[v] = the smallest level r with
CDF_ref(r) >= CDF_img(v). Only train data is used for the reference; nothing is scored here.

Outputs under exports/naip_diag/ (gitignored); figures in docs/diagnosis/.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import rasterio
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import naip_demo as nd

from bcd import geo
from bcd.infer import MEAN, STD, Predictor
from bcd.polygons import DEFAULT_CLEANUP, mask_to_polygons

OUT = Path("exports/naip_diag")
FIG = Path("docs/diagnosis")
AREAS = list(nd.AREAS)
MODELS = {"unet": "exports/siamese_unet/int8_static/model.onnx",
          "segformer": "exports/segformer_b0/int8_static/model.onnx"}
LUMA = np.array([0.299, 0.587, 0.114], np.float32)


def rgb_png(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8)


def rgb_tif(path: Path) -> np.ndarray:
    with rasterio.open(path) as ds:
        return ds.read().transpose(1, 2, 0)


class Acc:
    """Running per-channel histograms, luma histogram and sharpness over many images."""

    def __init__(self):
        self.hist = np.zeros((3, 256), np.int64)
        self.luma = np.zeros(256, np.int64)
        self.sharp_sum, self.sharp_n = 0.0, 0

    def add(self, img: np.ndarray) -> None:
        for c in range(3):
            self.hist[c] += np.bincount(img[..., c].ravel(), minlength=256)
        y = img.astype(np.float32) @ LUMA
        self.luma += np.bincount(np.clip(np.rint(y), 0, 255).astype(np.int64).ravel(), minlength=256)
        dx, dy = np.abs(np.diff(y, axis=1)), np.abs(np.diff(y, axis=0))
        self.sharp_sum += float(dx.sum() + dy.sum())
        self.sharp_n += dx.size + dy.size

    def summary(self) -> dict:
        v = np.arange(256)
        n = self.hist[0].sum()
        mean = (self.hist * v).sum(1) / n
        std = np.sqrt((self.hist * (v - mean[:, None]) ** 2).sum(1) / n)
        lcdf = np.cumsum(self.luma) / self.luma.sum()
        lmean = (self.luma * v).sum() / self.luma.sum()
        lstd = float(np.sqrt((self.luma * (v - lmean) ** 2).sum() / self.luma.sum()))
        return {
            "pixels": int(n),
            "mean_rgb": [round(float(m), 2) for m in mean], "std_rgb": [round(float(s), 2) for s in std],
            "normalised_mean_rgb": [round(float(m), 3) for m in (mean / 255 - MEAN) / STD],
            "normalised_std_rgb": [round(float(s), 3) for s in std / 255 / STD],
            "luma_percentiles_1_50_99": [int(np.searchsorted(lcdf, q)) for q in (0.01, 0.5, 0.99)],
            "luma_std": round(lstd, 2),
            "sharpness": round(self.sharp_sum / self.sharp_n, 3),
            "sharpness_per_luma_std": round(self.sharp_sum / self.sharp_n / lstd, 4),
        }


def stats(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    res = {}
    train = Acc()
    split = args.data / "train"
    names = sorted(f.name for f in (split / "A").iterdir() if f.suffix == ".png")
    for name in names:
        for side in ("A", "B"):
            train.add(rgb_png(split / side / name))
    res["levir_train"] = train.summary()
    np.save(OUT / "levir_train_hist.npy", train.hist)
    np.save(OUT / "levir_train_luma.npy", train.luma)
    for area in AREAS:
        for side in ("before", "after"):
            a = Acc()
            img = rgb_tif(nd.RAW / area / f"{side}.tif")
            a.add(img)
            res[f"{area}/{side}"] = {**a.summary(), "min": int(img.min()), "max": int(img.max())}
            np.save(OUT / f"luma_{area}_{side}.npy", a.luma)
    (OUT / "stats.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


def match_lut(src_hist: np.ndarray, ref_hist: np.ndarray) -> np.ndarray:
    """LUT[v] = smallest r with CDF_ref(r) >= CDF_src(v)."""
    cs = np.cumsum(src_hist) / src_hist.sum()
    cr = np.cumsum(ref_hist) / ref_hist.sum()
    return np.clip(np.searchsorted(cr, cs, side="left"), 0, 255).astype(np.uint8)


def histmatch(img: np.ndarray, ref: np.ndarray) -> np.ndarray:
    out = np.empty_like(img)
    for c in range(3):
        h = np.bincount(img[..., c].ravel(), minlength=256)
        out[..., c] = match_lut(h, ref[c])[img[..., c]]
    return out


def variants(args) -> None:
    ref = np.load(OUT / "levir_train_hist.npy")
    for area in AREAS:
        d = OUT / "histmatch" / area
        d.mkdir(parents=True, exist_ok=True)
        for side in ("before", "after"):
            src = nd.RAW / area / f"{side}.tif"
            with rasterio.open(src) as ds:
                profile = ds.profile
                img = ds.read().transpose(1, 2, 0)
            with rasterio.open(d / f"{side}.tif", "w", **profile) as dst:
                dst.write(histmatch(img, ref).transpose(2, 0, 1))
    for method in ("nearest", "cubic"):
        nd.fetch(AREAS, nd.PIXEL_M, nd.AREA_PX, resampling=method, raw=OUT / f"resample_{method}")
    # native pixel size: 0.6 m, nearest neighbour, the same 1024 m x 1024 m extent (1707 px)
    nd.fetch(AREAS, 0.6, 1707, resampling="nearest", raw=OUT / "native_0.6m_nearest")


VARIANT_DIRS = {
    "bilinear 0.5 m (demo)": nd.RAW,
    "histogram-matched to LEVIR train": OUT / "histmatch",
    "nearest 0.5 m": OUT / "resample_nearest",
    "cubic 0.5 m": OUT / "resample_cubic",
    "native 0.6 m (nearest)": OUT / "native_0.6m_nearest",
}
RUNS = [(v, "unet") for v in VARIANT_DIRS] + [("bilinear 0.5 m (demo)", "segformer"),
                                              ("histogram-matched to LEVIR train", "segformer")]


def run(args) -> None:
    preds = {k: Predictor(v) for k, v in MODELS.items()}
    rows = []
    for variant, model in RUNS:
        p = preds[model]
        for area in AREAS:
            d = VARIANT_DIRS[variant] / area
            with rasterio.open(d / "before.tif") as a, rasterio.open(d / "after.tif") as b:
                info = geo.check_pair(a, b)
                mask, prob = geo.predict_windows(a, b, p)
            polys, _ = mask_to_polygons(mask, DEFAULT_CLEANUP)
            pr = prob.astype(np.float32)
            rows.append({"variant": variant, "model": model, "area": area, "threshold": p.threshold,
                         "pixel_size_m": [round(v, 3) for v in info.pixel_size_m], "warnings": info.warnings,
                         "polygons": len(polys), "mask_share": round(float(mask.mean()), 5),
                         "max_prob": round(float(pr.max()), 4), "p99_9_prob": round(float(np.quantile(pr, 0.999)), 4)})
            print(rows[-1], flush=True)
            if variant == "histogram-matched to LEVIR train":
                gj = {"type": "FeatureCollection", "features": geo.to_wgs84_features(polys, prob, info)}
                (d / f"changes_{model}.geojson").write_text(json.dumps(gj))
    (OUT / "runs.json").write_text(json.dumps(rows, indent=2) + "\n")


def logit_stats(p: Predictor, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    from bcd.infer import to_tiles

    return p.logits(to_tiles(a), to_tiles(b)).ravel()


def summarise(x: np.ndarray, thr_logit: float) -> dict:
    return {"mean": round(float(x.mean()), 2), "p50": round(float(np.median(x)), 2),
            "p99": round(float(np.quantile(x, 0.99)), 2), "p99_9": round(float(np.quantile(x, 0.999)), 2),
            "max": round(float(x.max()), 2), "share_above_threshold": round(float((x > thr_logit).mean()), 5)}


def logits(args) -> None:
    p = Predictor(MODELS["unet"])
    thr = float(np.log(p.threshold / (1 - p.threshold)))
    res = {"model_version": p.version, "threshold": p.threshold, "threshold_logit": round(thr, 3)}
    # LEVIR-CD val (not test): all 64 pairs, the 1024 x 1024 images as 16 tiles each
    split = args.data / "val"
    names = sorted(f.name for f in (split / "A").iterdir() if f.suffix == ".png")
    acc = {"real": [], "same_before": [], "same_after": [], "swapped": []}
    for name in names:
        a, b = rgb_png(split / "A" / name), rgb_png(split / "B" / name)
        acc["real"].append(logit_stats(p, a, b))
        acc["same_before"].append(logit_stats(p, a, a))
        acc["same_after"].append(logit_stats(p, b, b))
        acc["swapped"].append(logit_stats(p, b, a))
    res["levir_val"] = {k: summarise(np.concatenate(v), thr) for k, v in acc.items()}
    for area in AREAS:
        a = rgb_tif(nd.RAW / area / "before.tif")
        b = rgb_tif(nd.RAW / area / "after.tif")
        res[area] = {"real": summarise(logit_stats(p, a, b), thr), "same_before": summarise(logit_stats(p, a, a), thr),
                     "same_after": summarise(logit_stats(p, b, b), thr), "swapped": summarise(logit_stats(p, b, a), thr)}
        print(area, res[area], flush=True)
    (OUT / "logits.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res["levir_val"], indent=2))


def features(args) -> None:
    """Per encoder scale: mean |activation| and mean |f(before) - f(after)| of the FP32 U-Net (runs/.../best.pt).
    LEVIR-CD val is split into changed and unchanged pixels (label max-pooled to each scale)."""
    import torch
    import torch.nn.functional as F

    from bcd.engine import load_checkpoint
    from bcd.infer import to_tiles

    model, _ = load_checkpoint(args.checkpoint, torch.device("cpu"))
    torch.set_num_threads(4)

    def feats(a: np.ndarray, b: np.ndarray):
        with torch.no_grad():
            ta, tb = torch.from_numpy(to_tiles(a)), torch.from_numpy(to_tiles(b))
            out = []
            for i in range(0, len(ta), 16):
                f = model.encoder(torch.cat([ta[i:i + 16], tb[i:i + 16]]))
                n = len(ta[i:i + 16])
                out.append([(x[:n].abs().mean(1), (x[:n] - x[n:]).abs().mean(1)) for x in f])
            return [(torch.cat([o[k][0] for o in out]), torch.cat([o[k][1] for o in out])) for k in range(len(out[0]))]

    res = {}
    split = args.data / "val"
    names = sorted(f.name for f in (split / "A").iterdir() if f.suffix == ".png")
    act, dch, dun = None, None, None
    for name in names:
        a, b = rgb_png(split / "A" / name), rgb_png(split / "B" / name)
        lab = (rgb_png(split / "label" / name)[..., 0] > 0).astype(np.float32)
        lt = torch.from_numpy(lab.reshape(4, 256, 4, 256).transpose(0, 2, 1, 3).reshape(16, 1, 256, 256))
        fs = feats(a, b)
        if act is None:
            act, dch, dun = [[] for _ in fs], [[] for _ in fs], [[] for _ in fs]
        for k, (m, d) in enumerate(fs):
            lk = F.max_pool2d(lt, 2 ** k).squeeze(1) > 0 if k else lt.squeeze(1) > 0
            act[k].append(m.ravel())
            dch[k].append(d[lk])
            dun[k].append(d[~lk])
    res["levir_val"] = [{"scale": k, "mean_abs_activation": round(float(torch.cat(act[k]).mean()), 4),
                         "diff_changed_px": round(float(torch.cat(dch[k]).mean()), 4),
                         "diff_unchanged_px": round(float(torch.cat(dun[k]).mean()), 4)} for k in range(len(act))]
    for variant in ("bilinear 0.5 m (demo)", "histogram-matched to LEVIR train"):
        for area in AREAS:
            d = VARIANT_DIRS[variant] / area
            fs = feats(rgb_tif(d / "before.tif"), rgb_tif(d / "after.tif"))
            res[f"{variant}/{area}"] = [
                {"scale": k, "mean_abs_activation": round(float(m.mean()), 4), "diff_all_px": round(float(dd.mean()), 4),
                 "diff_p99_px": round(float(torch.quantile(dd.ravel()[::7], 0.99)), 4)} for k, (m, dd) in enumerate(fs)]
            print(variant, area, res[f"{variant}/{area}"], flush=True)
    (OUT / "features.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res["levir_val"], indent=2))


def degrade(args) -> None:
    """U-Net INT8 static val F1 (its own threshold) on LEVIR-CD val as is, histogram-matched to the pooled NAIP
    histogram (all six NAIP images), blurred to NAIP's mean contrast-normalised sharpness, and both. The blur sigma
    is the grid value whose sharpness on 16 val images is closest to NAIP's (an image statistic, not a score)."""
    import cv2

    p = Predictor(MODELS["unet"])
    st = json.loads((OUT / "stats.json").read_text())
    naip_sharp = float(np.mean([v["sharpness_per_luma_std"] for k, v in st.items() if k != "levir_train"]))
    naip_hist = np.zeros((3, 256), np.int64)
    for area in AREAS:
        for side in ("before", "after"):
            img = rgb_tif(nd.RAW / area / f"{side}.tif")
            for c in range(3):
                naip_hist[c] += np.bincount(img[..., c].ravel(), minlength=256)
    split = args.data / "val"
    names = sorted(f.name for f in (split / "A").iterdir() if f.suffix == ".png")
    pairs = [(rgb_png(split / "A" / n), rgb_png(split / "B" / n), rgb_png(split / "label" / n)[..., 0] > 0)
             for n in names]

    def blur(x, s):
        return cv2.GaussianBlur(x, (0, 0), s) if s else x

    sig_grid = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
    sharp = {}
    for s in sig_grid:
        a = Acc()
        for x, _, _ in pairs[:16]:
            a.add(blur(x, s))
        sharp[s] = a.summary()["sharpness_per_luma_std"]
    sigma = min(sig_grid, key=lambda s: abs(sharp[s] - naip_sharp))
    res = {"naip_mean_sharpness_per_luma_std": round(naip_sharp, 3), "sharpness_by_sigma_val16": sharp, "sigma": sigma,
           "threshold": p.threshold, "model_version": p.version, "rows": []}
    for name, f in [("val as is", lambda x: x),
                    ("histogram-matched to NAIP", lambda x: histmatch(x, naip_hist)),
                    (f"Gaussian blur sigma {sigma}", lambda x: blur(x, sigma)),
                    ("matched to NAIP + blur", lambda x: blur(histmatch(x, naip_hist), sigma))]:
        tp = fp = fn = 0
        for a, b, lab in pairs:
            m = p.predict(f(a), f(b)).mask
            tp += int((m & lab).sum())
            fp += int((m & ~lab).sum())
            fn += int((~m & lab).sum())
        f1 = 2 * tp / (2 * tp + fp + fn)
        res["rows"].append({"input": name, "tp": tp, "fp": fp, "fn": fn, "f1": round(f1, 4),
                            "precision": round(tp / max(tp + fp, 1), 4), "recall": round(tp / (tp + fn), 4)})
        print(res["rows"][-1], flush=True)
    (OUT / "degrade.json").write_text(json.dumps(res, indent=2) + "\n")


def figures(args) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    FIG.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(9, 4.2), dpi=110)
    ref = np.load(OUT / "levir_train_luma.npy")
    ax.plot(ref / ref.sum(), color="black", lw=2.2, label="LEVIR-CD train (A and B)")
    colors = {"hutto_tx": "#1f77b4", "manor_tx": "#2ca02c", "princeton_tx": "#d62728"}
    for area in AREAS:
        for side, ls in (("before", "--"), ("after", "-")):
            h = np.load(OUT / f"luma_{area}_{side}.npy")
            year = 2018 if side == "before" else 2022
            ax.plot(h / h.sum(), color=colors[area], ls=ls, lw=1.2, label=f"{area} {year}")
    ax.set_xlabel("brightness (luma, 0-255)")
    ax.set_ylabel("share of pixels")
    ax.set_xlim(0, 255)
    ax.legend(fontsize=8, ncol=2)
    ax.set_title("Brightness histograms: LEVIR-CD train vs NAIP areas (0.5 m, bilinear)")
    fig.tight_layout()
    fig.savefig(FIG / "brightness_histograms.png")
    # histogram-matched inputs with both models' polygons, 640 px panels
    for area in AREAS:
        d = OUT / "histmatch" / area
        with rasterio.open(d / "after.tif") as ds:
            crs, transform = ds.crs, ds.transform
        before, after = rgb_tif(d / "before.tif"), rgb_tif(d / "after.tif")
        panel = 480
        scale = panel / before.shape[1]
        ims = [nd._label(Image.fromarray(x).resize((panel, panel), Image.LANCZOS), t)
               for x, t in ((before, "2018, matched"), (after, "2022, matched"))]
        for model, title in (("unet", "U-Net"), ("segformer", "SegFormer")):
            gj = json.loads((d / f"changes_{model}.geojson").read_text())
            ims.append(nd._label(nd.overlay(after, gj, crs, transform, scale), f"{title}: {len(gj['features'])}"))
        strip = Image.new("RGB", (4 * panel + 3 * 6, panel), "white")
        for i, im in enumerate(ims):
            strip.paste(im, (i * (panel + 6), 0))
        strip.save(FIG / f"histmatch_{area}.jpg", quality=85)
    # U-Net on the resampling variants, 480 px panels
    pred = Predictor(MODELS["unet"])
    for area in AREAS:
        ims = []
        for v in ("nearest 0.5 m", "cubic 0.5 m", "native 0.6 m (nearest)"):
            d = VARIANT_DIRS[v] / area
            with rasterio.open(d / "before.tif") as a, rasterio.open(d / "after.tif") as b:
                info = geo.check_pair(a, b)
                mask, prob = geo.predict_windows(a, b, pred)
                crs, transform = b.crs, b.transform
            polys, _ = mask_to_polygons(mask, DEFAULT_CLEANUP)
            gj = {"features": geo.to_wgs84_features(polys, prob, info)}
            after = rgb_tif(d / "after.tif")
            ims.append(nd._label(nd.overlay(after, gj, crs, transform, 480 / after.shape[1]), f"U-Net, {v}: {len(polys)}"))
        strip = Image.new("RGB", (3 * 480 + 2 * 6, 480), "white")
        for i, im in enumerate(ims):
            strip.paste(im, (i * 486, 0))
        strip.save(FIG / f"resampling_{area}.jpg", quality=85)
    print({p.name: p.stat().st_size for p in sorted(FIG.iterdir())})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["stats", "variants", "run", "logits", "features", "degrade", "figures"])
    ap.add_argument("--checkpoint", type=Path, default=Path("runs/siamese_unet/best.pt"))
    ap.add_argument("--data", type=Path, default=Path("data/LEVIR-CD"))
    args = ap.parse_args()
    {"stats": stats, "variants": variants, "run": run, "logits": logits, "features": features, "degrade": degrade,
     "figures": figures}[args.step](args)


if __name__ == "__main__":
    main()

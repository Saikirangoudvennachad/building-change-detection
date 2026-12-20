"""Robust training pieces: RobustAug, the fixed degradations, multi-set checkpoint and threshold selection."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from conftest import make_fake_levir

from bcd import select_threshold as select_cli
from bcd import train as train_cli
from bcd.data import LevirCD, RobustAug
from bcd.degrade import KINDS, degrade


def test_robust_aug_is_deterministic_and_in_range():
    img = np.random.default_rng(0).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    aug = RobustAug()
    x1 = aug(img, np.random.default_rng(5))
    x2 = aug(img, np.random.default_rng(5))
    assert x1.dtype == np.uint8 and x1.shape == img.shape and (x1 == x2).all()
    always = RobustAug(p_photometric=1.0, brightness=(60.0, 60.0), contrast=(0.35, 0.35), p_blur=1.0)
    y = always(img, np.random.default_rng(1)).astype(np.float32)
    assert y.mean() > img.mean() + 30 and y.std() < img.std() * 0.5  # brighter, lower contrast, blurred


def test_degradations_are_fixed_functions():
    img = np.random.default_rng(1).integers(0, 256, (64, 64, 3), dtype=np.uint8)
    for kind in KINDS:
        assert (degrade(img, kind) == degrade(img, kind)).all() and degrade(img, kind).dtype == np.uint8
    assert (degrade(img, "both") == degrade(degrade(img, "colour"), "blur")).all()


def test_dataset_uses_robust_aug(fake_levir: Path):
    plain = LevirCD(fake_levir, "train", train=True, seed=0)
    robust = LevirCD(fake_levir, "train", train=True, seed=0, robust_aug=RobustAug(p_photometric=1.0, p_blur=1.0))
    assert not torch.equal(plain[0]["a"], robust[0]["a"]) and torch.equal(plain[0]["mask"], robust[0]["mask"])


def test_train_with_extra_val_sets_and_mean_threshold(fake_levir: Path, tmp_path: Path):
    extra = make_fake_levir(tmp_path / "degraded", "val", n=1, seed=1)
    out = tmp_path / "run"
    rc = train_cli.main(["--data", str(fake_levir), "--epochs", "2", "--batch-size", "4", "--workers", "0",
                         "--device", "cpu", "--out", str(out), "--no-mlflow", "--robust-aug",
                         "--val-extra", f"blur={extra}"])
    assert rc == 0
    rec = [json.loads(x) for x in (out / "metrics.jsonl").read_text().splitlines()]
    assert all("val_blur_f1" in r and abs(r["val_mean_f1"] - (r["val_f1"] + r["val_blur_f1"]) / 2) < 1e-9 for r in rec)
    best = torch.load(out / "best.pt", weights_only=False)
    assert best["epoch"] == max(rec, key=lambda r: r["val_mean_f1"])["epoch"]
    assert json.loads((out / "config.json").read_text())["robust_aug"]["blur_sigma"] == [0.5, 2.0]
    rc = select_cli.main(["--checkpoint", str(out / "best.pt"), "--data", str(fake_levir), str(extra),
                          "--workers", "0", "--device", "cpu", "--no-mlflow"])
    assert rc == 0
    t = json.loads((out / "threshold.json").read_text())
    assert t["criterion"].startswith("max mean F1") and len(t["val_at_selected"]) == 2
    i = [r["threshold"] for r in t["curve"]].index(t["threshold"])
    assert abs(t["curve"][i]["f1"] - np.mean([c[i]["f1"] for c in t["curves"].values()])) < 1e-9


def test_threshold_metrics_multi_set():
    from bcd import tracking
    thr = {"threshold": 0.31, "val_at_selected": {
        "data/LEVIR-CD": {"f1": 0.8}, "data/LEVIR-CD-degraded/blur": {"f1": 0.6}}}
    m = tracking.threshold_metrics(thr)
    assert m["threshold"] == 0.31
    assert abs(m["final_val_mean_f1"] - 0.7) < 1e-12
    assert m["final_val_blur_f1"] == 0.6 and m["final_val_LEVIR-CD_f1"] == 0.8


def test_pointscore_protocol():
    from shapely.geometry import box as sbox

    from bcd.pointscore import Counts, score_box
    bounds = (0, 0, 100, 100)
    pts = [(10, 10, True), (20, 10, True), (50, 50, True), (80, 80, False), (150, 50, True)]  # last: outside
    polys = [sbox(5, 5, 25, 15),        # two sure points -> correct, 2 houses
             sbox(75, 75, 85, 85),      # only an unsure point -> left out of precision
             sbox(60, 20, 70, 30),      # empty -> wrong
             sbox(45, 45, 130, 55)]     # centroid (87.5, 50) inside, contains (50, 50) -> correct
    c = score_box(bounds, pts, polys)
    assert (c.sure_points, c.unsure_points, c.found) == (3, 1, 3)
    assert (c.polygons_in_box, c.unsure_only, c.correct, c.points_in_correct) == (4, 1, 2, 3)
    m = c.metrics()
    assert m["recall"] == 1.0 and abs(m["precision"] - 2 / 3) < 1e-12 and m["houses_per_correct_polygon"] == 1.5
    # a polygon whose centroid is outside the box still finds a point but is not counted for precision
    c2 = score_box(bounds, [(98, 50, True)], [sbox(95, 40, 200, 60)])
    assert c2.found == 1 and c2.polygons_in_box == 0 and c2.metrics()["precision"] is None
    pooled = (c + c2).metrics()
    assert pooled["sure_points"] == 4 and pooled["found"] == 4
    assert Counts().metrics()["f1"] is None

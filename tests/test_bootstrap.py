"""Per-image evaluation counts and the paired bootstrap (scripts/paired_bootstrap.py)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np

from bcd import evaluate as evaluate_cli
from bcd import train as train_cli

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "paired_bootstrap.py"
spec = importlib.util.spec_from_file_location("paired_bootstrap", SCRIPT)
pb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pb)


def test_per_image_counts_sum_to_pooled(fake_levir: Path, tmp_path: Path):
    out = tmp_path / "run"
    assert train_cli.main(["--data", str(fake_levir), "--epochs", "1", "--batch-size", "4", "--workers", "0",
                           "--device", "cpu", "--no-mlflow", "--out", str(out)]) == 0
    # batch size 3 does not divide the 16 tiles per image, so batches straddle images
    assert evaluate_cli.main(["--checkpoint", str(out / "best.pt"), "--data", str(fake_levir), "--split", "train",
                              "--threshold", "0.5", "--batch-size", "3", "--workers", "0", "--device", "cpu",
                              "--no-mlflow", "--per-image", "--out", str(tmp_path / "e.json")]) == 0
    r = json.loads((tmp_path / "e.json").read_text())
    assert [p["name"] for p in r["per_image"]] == ["train_1.png", "train_2.png"]
    for k in ("tp", "fp", "fn", "tn"):
        assert sum(p[k] for p in r["per_image"]) == r[k]
    assert all(p["tp"] + p["fp"] + p["fn"] + p["tn"] == 512 * 512 for p in r["per_image"])


def test_bootstrap_matches_naive_loop_and_is_zero_for_identical_models():
    rng = np.random.default_rng(0)
    a = rng.integers(0, 1000, size=(20, 3))
    b = rng.integers(0, 1000, size=(20, 3))
    assert np.all(pb.paired_bootstrap(a, a, n=500) == 0)
    fast = pb.paired_bootstrap(a, b, n=300, seed=7)
    idx = np.random.default_rng(7).integers(0, 20, size=(300, 20))
    naive = [pb.pooled_f1(a[i].sum(0)) - pb.pooled_f1(b[i].sum(0)) for i in idx]
    assert np.allclose(fast, naive)

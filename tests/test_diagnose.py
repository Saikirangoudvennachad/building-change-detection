"""Histogram specification (bcd.histmatch, used by scripts/naip_diagnose.py and the --match-histogram option)."""

from __future__ import annotations

import numpy as np

from bcd.histmatch import histmatch, match_lut, reference


def test_matching_to_own_histogram_is_identity():
    rng = np.random.default_rng(0)
    img = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    ref = np.stack([np.bincount(img[..., c].ravel(), minlength=256) for c in range(3)])
    assert (histmatch(img, ref) == img).all()


def test_matching_moves_the_distribution_to_the_reference():
    rng = np.random.default_rng(1)
    img = rng.integers(100, 156, (128, 128, 3), dtype=np.uint8)  # narrow, bright
    ref = np.tile(np.bincount(rng.integers(0, 256, 100_000), minlength=256), (3, 1))  # uniform over 0-255
    out = histmatch(img, ref)
    assert out.min() < 10 and out.max() > 245 and abs(float(out.mean()) - 127.5) < 5


def test_lut_is_monotone():
    rng = np.random.default_rng(2)
    lut = match_lut(rng.integers(1, 50, 256), rng.integers(1, 50, 256))
    assert (np.diff(lut.astype(int)) >= 0).all() and lut.dtype == np.uint8


def test_reference_asset_is_levir_train_counts():
    ref = reference()
    assert ref.shape == (3, 256) and (ref >= 0).all()
    assert ref[0].sum() == ref[1].sum() == ref[2].sum() == 445 * 2 * 1024 * 1024

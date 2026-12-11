from __future__ import annotations

import pickle
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from bcd.data import MEAN, STD, LevirCD, augment, list_pairs


def denorm(x: torch.Tensor) -> np.ndarray:
    return np.clip(np.rint((x.numpy().transpose(1, 2, 0) * STD + MEAN) * 255), 0, 255).astype(np.uint8)


def test_eval_tiles_cover_every_pixel_once(fake_levir: Path):
    ds = LevirCD(fake_levir, "train", train=False, crop=256)
    assert ds.tiles_per_image == 4
    assert len(ds) == 2 * 4
    full = np.zeros((2, 512, 512), dtype=np.uint8)
    seen = np.zeros_like(full, dtype=int)
    for i in range(len(ds)):
        s = ds[i]
        y, x = s["origin"].tolist()
        full[s["image_index"], y:y + 256, x:x + 256] = s["mask"].numpy().astype(np.uint8)
        seen[s["image_index"], y:y + 256, x:x + 256] += 1
    assert (seen == 1).all()
    for idx, name in enumerate(ds.names):
        expected = np.asarray(Image.open(fake_levir / "train" / "label" / name)) > 127
        np.testing.assert_array_equal(full[idx].astype(bool), expected)


def test_eval_tiles_match_source_pixels(fake_levir: Path):
    ds = LevirCD(fake_levir, "train", train=False, crop=256)
    s = ds[3]  # image 0, bottom-right tile
    y, x = s["origin"].tolist()
    a = np.asarray(Image.open(fake_levir / "train" / "A" / ds.names[0]).convert("RGB"))
    np.testing.assert_array_equal(denorm(s["a"]), a[y:y + 256, x:x + 256])


def test_train_samples_shapes_and_types(fake_levir: Path):
    ds = LevirCD(fake_levir, "train", train=True, crop=256)
    assert len(ds) == 2 * ds.tiles_per_image
    s = ds[0]
    assert s["a"].shape == s["b"].shape == (3, 256, 256)
    assert s["mask"].shape == (256, 256)
    assert s["a"].dtype == torch.float32
    assert set(torch.unique(s["mask"]).tolist()) <= {0.0, 1.0}


def test_train_sampling_is_deterministic_per_epoch(fake_levir: Path):
    ds = LevirCD(fake_levir, "train", train=True, crop=256, seed=7)
    origins_e0 = [tuple(ds[i]["origin"].tolist()) for i in range(len(ds))]
    assert origins_e0 == [tuple(ds[i]["origin"].tolist()) for i in range(len(ds))]  # same epoch: same crops
    ds.set_epoch(1)
    origins_e1 = [tuple(ds[i]["origin"].tolist()) for i in range(len(ds))]
    assert origins_e0 != origins_e1  # new epoch: new random crops


def test_augment_keeps_images_and_mask_aligned():
    """In the fake data B = 255 - A exactly where the mask is 1; geometry must stay aligned."""
    rng = np.random.default_rng(0)
    a = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)
    m = np.zeros((64, 64), dtype=np.uint8)
    m[5:20, 30:60] = 1
    b = a.copy()
    b[m > 0] = 255 - b[m > 0]
    for seed in range(20):
        r = np.random.default_rng(seed)
        # replay the same RNG stream to know which geometric transform was drawn
        r_geo = np.random.default_rng(seed)
        aa, bb, mm = augment(a, b, m, r)
        k = int(r_geo.integers(4))
        expect_m = np.rot90(m, k)
        if r_geo.random() < 0.5:
            expect_m = expect_m[:, ::-1]
        if r_geo.random() < 0.5:
            expect_m = expect_m[::-1]
        np.testing.assert_array_equal(mm, expect_m)
        assert mm.sum() == m.sum()
        assert aa.shape == bb.shape == (64, 64, 3)


def test_cache_is_reused_and_dataset_pickles_small(fake_levir: Path):
    ds = LevirCD(fake_levir, "train", train=False)
    cache_file = fake_levir / "cache" / "train" / "A.npy"
    mtime = cache_file.stat().st_mtime_ns
    ds2 = LevirCD(fake_levir, "train", train=False)
    assert cache_file.stat().st_mtime_ns == mtime
    blob = pickle.dumps(ds2)
    assert len(blob) < 10_000  # memmaps are not pickled
    restored = pickle.loads(blob)
    assert torch.equal(restored[0]["mask"], ds[0]["mask"])


def test_missing_label_is_reported(fake_levir: Path):
    (fake_levir / "train" / "label" / "train_2.png").unlink()
    with pytest.raises(FileNotFoundError, match="label"):
        list_pairs(fake_levir / "train")


def test_crop_must_divide_image(fake_levir: Path):
    with pytest.raises(ValueError):
        LevirCD(fake_levir, "train", train=False, crop=300)

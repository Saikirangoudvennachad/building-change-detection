"""LEVIR-CD dataset: bitemporal image pairs (A = before, B = after) and binary change labels.

Expected layout (created by scripts/download_levircd.py):

    <root>/<split>/A/*.png       before image, RGB
    <root>/<split>/B/*.png       after image, RGB
    <root>/<split>/label/*.png   0 = no change, 255 = change

Train mode returns random crops with augmentation applied identically to both
images and the mask (flips, 90-degree rotations), plus independent mild
brightness/contrast jitter per image (the two dates have different lighting).
Eval mode tiles every image into non-overlapping crops, so every pixel of the
split is scored exactly once.

The decoded images are cached as uint8 .npy memmaps on first use; decoding
three 1024x1024 PNGs per sample would otherwise bottleneck training.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset

# ImageNet statistics, a common default for RGB imagery
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def list_pairs(split_dir: Path) -> list[str]:
    names = sorted(p.name for p in (split_dir / "A").glob("*.png"))
    if not names:
        raise FileNotFoundError(f"no images in {split_dir / 'A'}")
    for sub in ("B", "label"):
        missing = [n for n in names if not (split_dir / sub / n).exists()]
        if missing:
            raise FileNotFoundError(f"{len(missing)} files missing in {split_dir / sub}, e.g. {missing[0]}")
    return names


def _load_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def _load_mask(path: Path) -> np.ndarray:
    with Image.open(path) as im:
        return (np.asarray(im.convert("L")) > 127).astype(np.uint8)


def build_cache(split_dir: Path, cache_dir: Path) -> dict[str, np.ndarray]:
    """Decode a split into three memmaps (A, B, label) and return them opened read-only."""
    names = list_pairs(split_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {k: cache_dir / f"{k}.npy" for k in ("A", "B", "label")}
    names_file = cache_dir / "names.txt"
    if not (all(p.exists() for p in paths.values()) and names_file.exists()
            and names_file.read_text().split() == names):
        h, w, _ = _load_rgb(split_dir / "A" / names[0]).shape
        n = len(names)
        arrays = {
            "A": np.lib.format.open_memmap(paths["A"].with_suffix(".tmp.npy"), "w+", np.uint8, (n, h, w, 3)),
            "B": np.lib.format.open_memmap(paths["B"].with_suffix(".tmp.npy"), "w+", np.uint8, (n, h, w, 3)),
            "label": np.lib.format.open_memmap(paths["label"].with_suffix(".tmp.npy"), "w+", np.uint8, (n, h, w)),
        }
        for i, name in enumerate(names):
            arrays["A"][i] = _load_rgb(split_dir / "A" / name)
            arrays["B"][i] = _load_rgb(split_dir / "B" / name)
            arrays["label"][i] = _load_mask(split_dir / "label" / name)
        for k, arr in arrays.items():
            arr.flush()
            del arr
            paths[k].with_suffix(".tmp.npy").rename(paths[k])
        names_file.write_text("\n".join(names))
    return {k: np.load(p, mmap_mode="r") for k, p in paths.items()}


def normalize(img: np.ndarray) -> torch.Tensor:
    """HWC uint8 -> CHW float32, ImageNet-normalized."""
    x = (img.astype(np.float32) / 255.0 - MEAN) / STD
    return torch.from_numpy(np.ascontiguousarray(x.transpose(2, 0, 1)))


@dataclass(frozen=True)
class RobustAug:
    """Photometric + blur augmentation for the robust U-Net, drawn independently for each date.

    Ranges were fixed before training (docs/robustness.md) to cover the NAIP demo statistics: luma median
    123-150 (LEVIR-CD train: 93), luma std 17-46 (48), contrast-normalised sharpness about 0.4 of LEVIR-CD's.
    With probability p_photometric: saturation, then gamma, then contrast about the crop's mean luma, then an
    additive brightness shift (0-255 units), clipped to 0-255. Then, with probability p_blur, a Gaussian blur.
    """

    p_photometric: float = 0.8
    saturation: tuple[float, float] = (0.5, 1.2)
    gamma: tuple[float, float] = (0.7, 1.4)
    contrast: tuple[float, float] = (0.35, 1.15)
    brightness: tuple[float, float] = (-20.0, 60.0)
    p_blur: float = 0.5
    blur_sigma: tuple[float, float] = (0.5, 2.0)

    def as_dict(self) -> dict:
        return asdict(self)

    def __call__(self, img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        x = img.astype(np.float32)
        if rng.random() < self.p_photometric:
            sat = rng.uniform(*self.saturation)
            gamma = rng.uniform(*self.gamma)
            contrast = rng.uniform(*self.contrast)
            brightness = rng.uniform(*self.brightness)
            gray = x @ np.array([0.299, 0.587, 0.114], np.float32)
            x = gray[..., None] + sat * (x - gray[..., None])
            x = 255.0 * (np.clip(x, 0, 255) / 255.0) ** gamma
            mean = float((x @ np.array([0.299, 0.587, 0.114], np.float32)).mean())
            x = (x - mean) * contrast + mean + brightness
        x = np.clip(x, 0, 255).astype(np.uint8)
        if rng.random() < self.p_blur:
            x = cv2.GaussianBlur(x, (0, 0), rng.uniform(*self.blur_sigma))
        return x


def augment(a: np.ndarray, b: np.ndarray, m: np.ndarray, rng: np.random.Generator, robust: RobustAug | None = None):
    """Same geometric transform for a, b, m; independent photometric jitter for a and b (the Phase 1 jitter, or
    RobustAug when given, which replaces it)."""
    k = int(rng.integers(4))
    a, b, m = np.rot90(a, k), np.rot90(b, k), np.rot90(m, k)
    if rng.random() < 0.5:
        a, b, m = a[:, ::-1], b[:, ::-1], m[:, ::-1]
    if rng.random() < 0.5:
        a, b, m = a[::-1], b[::-1], m[::-1]

    def jitter(img: np.ndarray) -> np.ndarray:
        if rng.random() < 0.8:
            contrast = rng.uniform(0.8, 1.2)
            brightness = rng.uniform(-20, 20)
            mean = img.mean()
            img = np.clip((img.astype(np.float32) - mean) * contrast + mean + brightness, 0, 255).astype(np.uint8)
        return img

    if robust is not None:
        return robust(np.ascontiguousarray(a), rng), robust(np.ascontiguousarray(b), rng), m
    return jitter(a), jitter(b), m


class LevirCD(Dataset):
    """Returns dicts with 'a', 'b' (3xHxW float tensors) and 'mask' (HxW float tensor of 0/1)."""

    def __init__(
        self,
        root: str | Path,
        split: str,
        train: bool,
        crop: int = 256,
        samples_per_image: int | None = None,
        cache_root: str | Path | None = None,
        seed: int = 0,
        robust_aug: RobustAug | None = None,
    ):
        self.split_dir = Path(root) / split
        self.names = list_pairs(self.split_dir)
        cache_dir = Path(cache_root or Path(root) / "cache") / split
        self.cache_dir = cache_dir
        self._arrays = build_cache(self.split_dir, cache_dir)
        self.train = train
        self.crop = crop
        _, self.h, self.w, _ = self.arrays["A"].shape
        if self.h % crop or self.w % crop:
            raise ValueError(f"image size {self.h}x{self.w} is not a multiple of crop {crop}")
        self.tiles_per_image = (self.h // crop) * (self.w // crop)
        # One "epoch" of training sees as many crops as the tiled split contains, unless overridden.
        self.samples_per_image = samples_per_image or self.tiles_per_image
        self.seed = seed
        self.epoch = 0
        self.robust_aug = robust_aug

    @property
    def arrays(self) -> dict[str, np.ndarray]:
        # Memmaps are reopened lazily so DataLoader workers (spawned on macOS)
        # do not receive a pickled copy of the whole split.
        if self._arrays is None:
            self._arrays = {k: np.load(self.cache_dir / f"{k}.npy", mmap_mode="r") for k in ("A", "B", "label")}
        return self._arrays

    def __getstate__(self) -> dict:
        state = self.__dict__.copy()
        state["_arrays"] = None
        return state

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __len__(self) -> int:
        per = self.samples_per_image if self.train else self.tiles_per_image
        return len(self.names) * per

    def tile_origin(self, tile: int) -> tuple[int, int]:
        cols = self.w // self.crop
        return (tile // cols) * self.crop, (tile % cols) * self.crop

    def __getitem__(self, idx: int) -> dict:
        c = self.crop
        if self.train:
            img = idx // self.samples_per_image
            rng = np.random.default_rng((self.seed, self.epoch, idx))
            y = int(rng.integers(0, self.h - c + 1))
            x = int(rng.integers(0, self.w - c + 1))
        else:
            img, tile = divmod(idx, self.tiles_per_image)
            y, x = self.tile_origin(tile)
        a = np.asarray(self.arrays["A"][img, y:y + c, x:x + c])
        b = np.asarray(self.arrays["B"][img, y:y + c, x:x + c])
        m = np.asarray(self.arrays["label"][img, y:y + c, x:x + c])
        if self.train:
            a, b, m = augment(a, b, m, rng, self.robust_aug)
        return {
            "a": normalize(a),
            "b": normalize(b),
            "mask": torch.from_numpy(np.ascontiguousarray(m).astype(np.float32)),
            "image_index": img,
            "origin": torch.tensor([y, x]),
        }

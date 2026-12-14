from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image


def make_fake_levir(root: Path, split: str, n: int = 2, size: int = 512, seed: int = 0) -> Path:
    """Write n random A/B pairs and labels where label = 255 inside a known square."""
    rng = np.random.default_rng(seed)
    for sub in ("A", "B", "label"):
        (root / split / sub).mkdir(parents=True, exist_ok=True)
    for i in range(n):
        name = f"{split}_{i + 1}.png"
        a = rng.integers(0, 256, (size, size, 3), dtype=np.uint8)
        b = a.copy()
        label = np.zeros((size, size), dtype=np.uint8)
        y0 = 40 + 10 * i
        label[y0:y0 + 100, 60:200] = 255
        b[label > 0] = 255 - b[label > 0]
        Image.fromarray(a).save(root / split / "A" / name)
        Image.fromarray(b).save(root / split / "B" / name)
        Image.fromarray(label).save(root / split / "label" / name)
    return root


@pytest.fixture
def fake_levir(tmp_path: Path) -> Path:
    root = tmp_path / "LEVIR-CD"
    make_fake_levir(root, "train", n=2)
    make_fake_levir(root, "val", n=1, seed=1)
    return root


@pytest.fixture(scope="session", autouse=True)
def isolated_mlflow(tmp_path_factory):
    """All tests log to one throwaway SQLite store, never to the project's mlruns/."""
    import os

    db = tmp_path_factory.mktemp("mlruns") / "mlflow.db"
    old = os.environ.get("MLFLOW_TRACKING_URI")
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{db}"
    yield os.environ["MLFLOW_TRACKING_URI"]
    if old is None:
        os.environ.pop("MLFLOW_TRACKING_URI", None)
    else:
        os.environ["MLFLOW_TRACKING_URI"] = old

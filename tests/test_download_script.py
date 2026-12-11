"""Tests for the offline parts of scripts/download_levircd.py (no network)."""

from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_levircd.py"
spec = importlib.util.spec_from_file_location("download_levircd", SCRIPT)
dl = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dl)


def test_refuses_without_accepting_terms(monkeypatch, capsys):
    monkeypatch.setattr("sys.argv", ["download_levircd.py"])
    assert dl.main() == 2
    assert "academic" in capsys.readouterr().out


def test_safe_extract_rejects_path_traversal(tmp_path: Path):
    z = tmp_path / "bad.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("../evil.png", b"x")
    with pytest.raises(RuntimeError, match="unsafe"):
        dl.safe_extract(z, tmp_path / "out")
    assert not (tmp_path / "evil.png").exists()


def test_extract_and_arrange_flat_layout(tmp_path: Path):
    z = tmp_path / "val.zip"
    with zipfile.ZipFile(z, "w") as zf:
        for sub in ("A", "B", "label"):
            for i in (1, 2):
                zf.writestr(f"{sub}/val_{i}.png", b"png")
        zf.writestr("readme.txt", b"ignored")
    extract = tmp_path / "extract"
    extract.mkdir()
    dl.safe_extract(z, extract)
    n = dl.arrange(extract, "val", tmp_path / "LEVIR-CD")
    assert n == 2
    assert sorted(p.name for p in (tmp_path / "LEVIR-CD" / "val" / "label").iterdir()) == ["val_1.png", "val_2.png"]


def test_arrange_detects_mismatch(tmp_path: Path):
    for sub, names in {"A": ["x_1.png", "x_2.png"], "B": ["x_1.png", "x_2.png"], "label": ["x_1.png"]}.items():
        d = tmp_path / "extract" / sub
        d.mkdir(parents=True)
        for n in names:
            (d / n).write_bytes(b"png")
    with pytest.raises(RuntimeError, match="mismatched"):
        dl.arrange(tmp_path / "extract", "train", tmp_path / "LEVIR-CD")

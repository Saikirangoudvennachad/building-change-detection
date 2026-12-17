"""Pretrained-encoder loading, without the real MiT-b0 file: a synthetic checkpoint in Hugging Face
naming is built from a random encoder, so the name mapping, the sha256 check and the training flag
are all tested in CI."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from bcd import pretrained
from bcd import train as train_cli
from bcd.models import build_model

PRE = "segformer.encoder."
TO_HF = {
    "norm1": "layer_norm_1",
    "norm2": "layer_norm_2",
    "attn.q": "attention.self.query",
    "attn.sr": "attention.self.sr",
    "attn.norm": "attention.self.layer_norm",
    "attn.proj": "attention.output.dense",
    "ffn.fc1": "mlp.dense1",
    "ffn.dwconv": "mlp.dwconv.dwconv",
    "ffn.fc2": "mlp.dense2",
}


def to_hf(state: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Inverse of pretrained.convert, written independently of it."""
    hf: dict[str, torch.Tensor] = {"classifier.weight": torch.zeros(1000, 256), "classifier.bias": torch.zeros(1000)}
    for k, v in state.items():
        p = k.split(".")
        if p[0] == "embeds":
            hf[f"{PRE}patch_embeddings.{p[1]}.{'layer_norm' if p[2] == 'norm' else 'proj'}.{p[3]}"] = v
        elif p[0] == "norms":
            hf[f"{PRE}layer_norm.{p[1]}.{p[2]}"] = v
        else:  # stages.i.j.<mod>.<param>
            stage, blk, mod, param = p[1], p[2], ".".join(p[3:-1]), p[-1]
            base = f"{PRE}block.{stage}.{blk}."
            if mod == "attn.kv":
                key, value = v.chunk(2, dim=0)
                hf[f"{base}attention.self.key.{param}"] = key
                hf[f"{base}attention.self.value.{param}"] = value
            else:
                hf[f"{base}{TO_HF[mod]}.{param}"] = v
    return hf


@pytest.fixture
def fake_weights(tmp_path: Path, monkeypatch) -> tuple[Path, dict[str, torch.Tensor]]:
    torch.manual_seed(123)
    source = build_model("segformer_b0").encoder.state_dict()
    path = tmp_path / "pytorch_model.bin"
    torch.save(to_hf(source), path)
    monkeypatch.setattr(pretrained, "SHA256", pretrained.sha256_of(path))
    return path, source


def test_convert_and_strict_load_round_trip(fake_weights):
    path, source = fake_weights
    torch.manual_seed(0)
    enc = build_model("segformer_b0").encoder
    pretrained.load_into(enc, path)
    loaded = enc.state_dict()
    assert loaded.keys() == source.keys()
    assert all(torch.equal(loaded[k], source[k]) for k in source)


def test_sha256_mismatch_refuses_to_load(tmp_path: Path):
    bad = tmp_path / "pytorch_model.bin"
    bad.write_bytes(b"not the pinned file")
    with pytest.raises(ValueError, match="sha256"):
        pretrained.load_into(build_model("segformer_b0").encoder, bad)


def test_train_flag_initialises_encoder(fake_levir: Path, tmp_path: Path, fake_weights):
    path, source = fake_weights
    out = tmp_path / "run"
    assert train_cli.main(["--data", str(fake_levir), "--model", "segformer_b0", "--epochs", "1", "--batch-size", "4",
                           "--lr", "0", "--workers", "0", "--device", "cpu", "--no-mlflow",
                           "--pretrained-encoder", str(path), "--out", str(out)]) == 0
    ckpt = torch.load(out / "last.pt", map_location="cpu", weights_only=False)
    enc = {k[len("encoder."):]: v for k, v in ckpt["state_dict"].items() if k.startswith("encoder.")}
    # lr 0 keeps the weights where they started, so they must equal the "pretrained" ones
    assert all(torch.equal(enc[k], source[k]) for k in source)
    import json
    assert json.loads((out / "config.json").read_text())["pretrained_encoder_sha256"] == pretrained.SHA256


def test_flag_rejects_unet(fake_levir: Path, tmp_path: Path, fake_weights):
    with pytest.raises(SystemExit):
        train_cli.main(["--data", str(fake_levir), "--epochs", "1", "--workers", "0", "--device", "cpu",
                        "--no-mlflow", "--pretrained-encoder", str(fake_weights[0]), "--out", str(tmp_path / "u")])

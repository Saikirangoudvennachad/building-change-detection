"""Load ImageNet-1k pretrained MiT-b0 encoder weights into bcd's SegFormerCD encoder.

Used by `bcd.train --pretrained-encoder PATH` and scripts/scale_ladder.py.

Source: https://huggingface.co/nvidia/mit-b0 at commit 80983a413c30d36a39c20203974ae7807835e2b4,
file pytorch_model.bin (14,380,029 bytes, sha256 4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc).
License: NVIDIA Source Code License for SegFormer (https://github.com/NVlabs/SegFormer/blob/master/LICENSE):
non-commercial use only ("research or evaluation purposes only"), and the same applies to derivative
works, including any model fine-tuned from these weights. The weights live in data/ (gitignored) and
are never committed or published, and neither is anything trained from them.

    curl -sSfL -o data/pretrained/mit-b0/pytorch_model.bin \\
      https://huggingface.co/nvidia/mit-b0/resolve/80983a413c30d36a39c20203974ae7807835e2b4/pytorch_model.bin
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import torch
from torch import nn

DEFAULT_PATH = Path("data/pretrained/mit-b0/pytorch_model.bin")
SHA256 = "4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc"


def convert(hf: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Hugging Face SegformerForImageClassification names -> bcd MixTransformer names (classifier dropped)."""
    out: dict[str, torch.Tensor] = {}
    pre = "segformer.encoder."
    for k, v in hf.items():
        if not k.startswith(pre):
            continue
        parts = k[len(pre) :].split(".")
        if parts[0] == "patch_embeddings":  # patch_embeddings.i.{proj,layer_norm}.*
            out[f"embeds.{parts[1]}.{'norm' if parts[2] == 'layer_norm' else 'proj'}.{parts[3]}"] = v
        elif parts[0] == "layer_norm":  # layer_norm.i.*
            out[f"norms.{parts[1]}.{parts[2]}"] = v
        elif parts[0] == "block":  # block.i.j.<rest>
            stage, blk, rest = parts[1], parts[2], ".".join(parts[3:])
            mapping = {
                "layer_norm_1": "norm1",
                "layer_norm_2": "norm2",
                "attention.self.query": "attn.q",
                "attention.self.sr": "attn.sr",
                "attention.self.layer_norm": "attn.norm",
                "attention.output.dense": "attn.proj",
                "mlp.dense1": "ffn.fc1",
                "mlp.dwconv.dwconv": "ffn.dwconv",
                "mlp.dense2": "ffn.fc2",
            }
            mod, param = rest.rsplit(".", 1)
            if mod in ("attention.self.key", "attention.self.value"):
                continue  # merged into kv below
            out[f"stages.{stage}.{blk}.{mapping[mod]}.{param}"] = v
            if mod == "attention.self.query":
                base = f"{pre}block.{stage}.{blk}.attention.self"
                out[f"stages.{stage}.{blk}.attn.kv.{param}"] = torch.cat(
                    [hf[f"{base}.key.{param}"], hf[f"{base}.value.{param}"]], 0
                )
        else:
            raise KeyError(f"unexpected key {k}")
    return out


def load_into(encoder: nn.Module, path: Path = DEFAULT_PATH) -> None:
    """Strictly load the pretrained weights into a MixTransformer (every tensor must match)."""
    digest = sha256_of(path)
    if digest != SHA256:
        raise ValueError(f"{path}: sha256 {digest} does not match the pinned file")
    hf = torch.load(path, map_location="cpu", weights_only=True)
    encoder.load_state_dict(convert(hf), strict=True)


def sha256_of(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

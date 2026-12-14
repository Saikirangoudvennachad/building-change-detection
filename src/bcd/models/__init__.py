from __future__ import annotations

from torch import nn

from .segformer_cd import SegFormerCD
from .siamese_unet import SiameseUNet

MODELS = {
    "siamese_unet": SiameseUNet,
    "segformer_b0": SegFormerCD,  # MiT-B0 layout, trained from scratch
}


def build_model(name: str, **kwargs) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name](**kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

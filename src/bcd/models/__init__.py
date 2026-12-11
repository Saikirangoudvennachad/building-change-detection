from __future__ import annotations

from torch import nn

from .siamese_unet import SiameseUNet

MODELS = {
    "siamese_unet": SiameseUNet,
}


def build_model(name: str, **kwargs) -> nn.Module:
    if name not in MODELS:
        raise ValueError(f"unknown model {name!r}; choose from {sorted(MODELS)}")
    return MODELS[name](**kwargs)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())

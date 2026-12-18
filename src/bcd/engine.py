"""Shared pieces for training and evaluation: device choice, loss, evaluation loop, checkpoints."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .metrics import ChangeMetrics
from .models import build_model


def pick_device(name: str = "auto") -> torch.device:
    if name != "auto":
        return torch.device(name)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class BCEDiceLoss(nn.Module):
    """BCE handles per-pixel calibration; soft Dice counters the class imbalance (few changed pixels)."""

    def __init__(self, dice_weight: float = 1.0, eps: float = 1.0):
        super().__init__()
        self.dice_weight = dice_weight
        self.eps = eps

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        bce = F.binary_cross_entropy_with_logits(logits, target)
        prob = torch.sigmoid(logits)
        dims = tuple(range(1, prob.ndim))
        inter = (prob * target).sum(dims)
        dice = 1 - (2 * inter + self.eps) / (prob.sum(dims) + target.sum(dims) + self.eps)
        return bce + self.dice_weight * dice.mean()


BINS = 1000  # probability resolution for thresholding (thresholds are multiples of 1/BINS)


def prob_bins(prob: torch.Tensor) -> torch.Tensor:
    """Bin index in [0, BINS-1] for each probability; pixel is 'change' at threshold t iff bin >= round(t*BINS)."""
    return (prob * BINS).floor().clamp_(0, BINS - 1).long()


def binarize(prob: torch.Tensor, threshold: float) -> torch.Tensor:
    return prob_bins(prob) >= round(threshold * BINS)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, device: torch.device, threshold: float = 0.5,
             per_image: list[ChangeMetrics] | None = None, tiles_per_image: int = 0) -> ChangeMetrics:
    """Pooled metrics over the loader. If per_image is given (a list to fill), the loader must be unshuffled
    over a tiled split; tile i belongs to image i // tiles_per_image, and per-image counts are appended."""
    model.eval()
    metrics = ChangeMetrics()
    seen = 0
    for batch in loader:
        prob = torch.sigmoid(model(batch["a"].to(device), batch["b"].to(device))).cpu()
        pred, target = binarize(prob, threshold), batch["mask"] > 0.5
        metrics.update(pred, target)
        if per_image is not None:
            for j in range(pred.shape[0]):
                img = (seen + j) // tiles_per_image
                while len(per_image) <= img:
                    per_image.append(ChangeMetrics())
                per_image[img].update(pred[j], target[j])
            seen += pred.shape[0]
    return metrics


@torch.no_grad()
def probability_histograms(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Counts of changed / unchanged pixels per probability bin, over the whole loader."""
    model.eval()
    pos = torch.zeros(BINS, dtype=torch.long)
    neg = torch.zeros(BINS, dtype=torch.long)
    for batch in loader:
        prob = torch.sigmoid(model(batch["a"].to(device), batch["b"].to(device))).cpu()
        bins, target = prob_bins(prob), batch["mask"] > 0.5
        pos += torch.bincount(bins[target], minlength=BINS)
        neg += torch.bincount(bins[~target], minlength=BINS)
    return pos, neg


def metrics_from_histograms(pos: torch.Tensor, neg: torch.Tensor, threshold: float) -> ChangeMetrics:
    k = round(threshold * BINS)
    return ChangeMetrics(tp=int(pos[k:].sum()), fp=int(neg[k:].sum()),
                         fn=int(pos[:k].sum()), tn=int(neg[:k].sum()))


def rng_state() -> dict:
    """Random-number state that affects training (dropout, stochastic depth, init), for exact resume."""
    state = {"torch": torch.get_rng_state(), "numpy": np.random.get_state(), "python": random.getstate()}
    if torch.backends.mps.is_available():
        state["mps"] = torch.mps.get_rng_state()
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state: dict) -> None:
    torch.set_rng_state(state["torch"])
    np.random.set_state(state["numpy"])
    random.setstate(state["python"])
    if "mps" in state and torch.backends.mps.is_available():
        torch.mps.set_rng_state(state["mps"])
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def save_checkpoint(path: Path, model: nn.Module, model_name: str, model_kwargs: dict, extra: dict) -> None:
    # write to a temp file and rename, so a stop mid-save never leaves a corrupt checkpoint
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save({"model": model_name, "model_kwargs": model_kwargs, "state_dict": model.state_dict(), **extra}, tmp)
    tmp.replace(path)


def load_checkpoint(path: str | Path, device: torch.device) -> tuple[nn.Module, dict]:
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = build_model(ckpt["model"], **ckpt.get("model_kwargs", {}))
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt


def param_groups(model: nn.Module, weight_decay: float, no_decay_1d: bool = False) -> list[dict]:
    """Optimizer parameter groups. With no_decay_1d, 1-D tensors (norm weights, biases) get no weight decay,
    the usual split for transformers; otherwise every tensor is decayed (what Phase 1 used)."""
    params = [p for p in model.parameters() if p.requires_grad]
    if not no_decay_1d:
        return [{"params": params, "weight_decay": weight_decay}]
    decay = [p for p in params if p.ndim > 1]
    rest = [p for p in params if p.ndim <= 1]
    return [{"params": decay, "weight_decay": weight_decay}, {"params": rest, "weight_decay": 0.0}]

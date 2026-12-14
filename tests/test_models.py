"""Model tests that need no dataset: shapes, shared-encoder symmetry, train-vs-eval consistency."""

from __future__ import annotations

import pytest
import torch
from torch import nn

from bcd.models import MODELS, build_model, count_parameters

# dropout / stochastic depth make train != eval by design; switch them off where the check needs it
NO_RANDOMNESS = {"siamese_unet": {}, "segformer_b0": {"drop_path_rate": 0.0, "dropout": 0.0}}


def train_eval_gap(model: nn.Module, size: int = 128, n: int = 4) -> float:
    """Relative max difference between train-mode and eval-mode outputs, after setting the
    BatchNorm running stats to exactly the statistics of that one train-mode forward pass.

    If the shared encoder normalizes both dates together (one batch), eval mode then
    reproduces train mode. If the dates are normalized separately in training (the bug
    the Phase 1 overfit check found), the running stats mix both dates and eval differs.
    The 'after' image is the 'before' image with very different brightness/contrast,
    which is exactly when per-date statistics diverge.
    """
    for m in model.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.reset_running_stats()
            m.momentum = None  # cumulative average: after one forward, running = batch stats
    torch.manual_seed(0)
    a = torch.randn(n, 3, size, size)
    b = a * 3 + 2 + 0.1 * torch.randn_like(a)
    with torch.no_grad():
        model.train()
        out_train = model(a, b)
        model.eval()
        out_eval = model(a, b)
    return ((out_train - out_eval).abs().max() / out_eval.std()).item()


@pytest.mark.parametrize("name", sorted(MODELS))
@pytest.mark.parametrize("size", [(256, 256), (64, 96)])
def test_output_shape(name, size):
    model = build_model(name)
    a = torch.randn(2, 3, *size)
    assert model(a, torch.randn_like(a)).shape == (2, *size)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_swapping_dates_gives_same_output(name):
    """Shared encoder + |f(a) - f(b)| is symmetric in the two dates."""
    torch.manual_seed(0)
    model = build_model(name).eval()
    a, b = torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model(a, b), model(b, a), atol=1e-5)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_identical_dates_give_identical_output_for_any_scene(name):
    """No change between dates -> the encoder differences are all zero -> output is scene-independent."""
    torch.manual_seed(0)
    model = build_model(name).eval()
    x1, x2 = torch.randn(1, 3, 64, 64), torch.randn(1, 3, 64, 64)
    with torch.no_grad():
        assert torch.allclose(model(x1, x1), model(x2, x2), atol=1e-5)


@pytest.mark.parametrize("name", sorted(MODELS))
def test_train_and_eval_mode_agree(name):
    torch.manual_seed(1)
    assert train_eval_gap(build_model(name, **NO_RANDOMNESS[name])) < 0.05


def test_train_eval_check_catches_separate_date_normalization():
    """The check must fail on the Phase 1 bug, re-created with separate_dates=True."""
    torch.manual_seed(1)
    assert train_eval_gap(build_model("siamese_unet", separate_dates=True)) > 1.0


def test_encoders_share_weights_between_dates():
    """Each model has exactly one encoder; both dates go through it in a single call."""
    for name in MODELS:
        model = build_model(name)
        calls: list[int] = []
        model.encoder.register_forward_hook(lambda m, inp, out, calls=calls: calls.append(inp[0].shape[0]))
        model(torch.randn(3, 3, 64, 64), torch.randn(3, 3, 64, 64))
        assert calls == [6], name


def test_segformer_b0_size():
    model = build_model("segformer_b0")
    # MiT-B0 encoder is ~3.3M parameters in the SegFormer paper
    assert 3.2e6 < count_parameters(model.encoder) < 3.4e6

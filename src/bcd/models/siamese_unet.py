"""Siamese U-Net baseline (FC-Siam-diff style, Daudt et al., ICIP 2018).

One encoder with shared weights processes the before and after images. At each
scale the decoder receives the absolute difference of the two feature maps as
its skip connection, so it only sees what changed. Output: one logit per pixel
for the 'change' class.
"""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F


class ConvBlock(nn.Sequential):
    def __init__(self, cin: int, cout: int):
        super().__init__(
            nn.Conv2d(cin, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
            nn.Conv2d(cout, cout, 3, padding=1, bias=False),
            nn.BatchNorm2d(cout),
            nn.ReLU(inplace=True),
        )


class Encoder(nn.Module):
    def __init__(self, in_ch: int, widths: tuple[int, ...]):
        super().__init__()
        self.stages = nn.ModuleList()
        prev = in_ch
        for w in widths:
            self.stages.append(ConvBlock(prev, w))
            prev = w

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats = []
        for i, stage in enumerate(self.stages):
            if i > 0:
                x = F.max_pool2d(x, 2)
            x = stage(x)
            feats.append(x)
        return feats


class SiameseUNet(nn.Module):
    def __init__(self, in_ch: int = 3, widths: tuple[int, ...] = (16, 32, 64, 128, 256),
                 separate_dates: bool = False):
        super().__init__()
        # separate_dates=True re-creates the original bug (two encoder calls) so the
        # overfit check can reproduce it; never use it for real training.
        self.separate_dates = separate_dates
        self.encoder = Encoder(in_ch, widths)
        self.up = nn.ModuleList()
        self.dec = nn.ModuleList()
        for deep, shallow in zip(widths[::-1][:-1], widths[::-1][1:]):
            self.up.append(nn.ConvTranspose2d(deep, shallow, 2, stride=2))
            self.dec.append(ConvBlock(2 * shallow, shallow))
        self.head = nn.Conv2d(widths[0], 1, 1)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        # Run both dates as one batch: BatchNorm then normalizes them with the same
        # statistics in training, matching what the shared running stats do in eval.
        # (Separate calls gave per-date batch stats in training only; the overfit check
        # exposed this as near-zero train loss but F1 0.58 in eval mode on the same tiles.)
        if self.separate_dates:
            diffs = [torch.abs(fa - fb) for fa, fb in zip(self.encoder(a), self.encoder(b))]
        else:
            feats = self.encoder(torch.cat([a, b], dim=0))
            n = a.shape[0]
            diffs = [torch.abs(f[:n] - f[n:]) for f in feats]
        x = diffs[-1]
        for up, dec, skip in zip(self.up, self.dec, diffs[-2::-1]):
            x = dec(torch.cat([up(x), skip], dim=1))
        return self.head(x).squeeze(1)

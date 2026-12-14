"""SegFormer-style change detection model, trained from scratch (no pretrained weights).

Encoder: a hierarchical Mix Transformer (MiT) with the MiT-B0 layout from Xie et al.,
"SegFormer: Simple and Efficient Design for Semantic Segmentation with Transformers"
(NeurIPS 2021): four stages at 1/4, 1/8, 1/16 and 1/32 resolution, overlapping patch
embeddings, efficient self-attention (keys/values spatially reduced by sr_ratio) and
Mix-FFN (an MLP with a 3x3 depthwise conv, which replaces positional encodings).

Change detection: one encoder with shared weights encodes both dates (as one batch).
At every stage the decoder takes |features(before) - features(after)|, projects each to
a common width with a linear layer, upsamples to 1/4 resolution, concatenates, fuses with
a 1x1 conv and predicts one 'change' logit per pixel; the logits are upsampled 4x.
This follows the all-MLP SegFormer decoder, applied to feature differences.

Implementation written for this project, following the paper's architecture description.
"""

from __future__ import annotations

import math

import torch
from torch import nn
from torch.nn import functional as F


def drop_path(x: torch.Tensor, p: float, training: bool) -> torch.Tensor:
    """Stochastic depth: drop the residual branch per sample."""
    if p == 0.0 or not training:
        return x
    keep = 1 - p
    mask = x.new_empty((x.shape[0],) + (1,) * (x.ndim - 1)).bernoulli_(keep)
    return x * mask / keep


class OverlapPatchEmbed(nn.Module):
    def __init__(self, cin: int, dim: int, kernel: int, stride: int):
        super().__init__()
        self.proj = nn.Conv2d(cin, dim, kernel, stride, padding=kernel // 2)
        self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, int, int]:
        x = self.proj(x)
        _, _, h, w = x.shape
        return self.norm(x.flatten(2).transpose(1, 2)), h, w


class EfficientSelfAttention(nn.Module):
    def __init__(self, dim: int, heads: int, sr_ratio: int):
        super().__init__()
        self.heads = heads
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)
        self.sr_ratio = sr_ratio
        if sr_ratio > 1:
            self.sr = nn.Conv2d(dim, dim, sr_ratio, sr_ratio)
            self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        b, n, c = x.shape
        q = self.q(x).reshape(b, n, self.heads, c // self.heads).transpose(1, 2)
        if self.sr_ratio > 1:
            kv_in = self.sr(x.transpose(1, 2).reshape(b, c, h, w)).flatten(2).transpose(1, 2)
            kv_in = self.norm(kv_in)
        else:
            kv_in = x
        k, v = self.kv(kv_in).reshape(b, -1, 2, self.heads, c // self.heads).permute(2, 0, 3, 1, 4)
        out = F.scaled_dot_product_attention(q, k, v)
        return self.proj(out.transpose(1, 2).reshape(b, n, c))


class MixFFN(nn.Module):
    def __init__(self, dim: int, hidden: int):
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.dwconv = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden)
        self.fc2 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        x = self.fc1(x)
        b, _, c = x.shape
        x = self.dwconv(x.transpose(1, 2).reshape(b, c, h, w)).flatten(2).transpose(1, 2)
        return self.fc2(F.gelu(x))


class Block(nn.Module):
    def __init__(self, dim: int, heads: int, sr_ratio: int, mlp_ratio: int, drop_path: float):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = EfficientSelfAttention(dim, heads, sr_ratio)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = MixFFN(dim, dim * mlp_ratio)
        self.drop_path = drop_path

    def forward(self, x: torch.Tensor, h: int, w: int) -> torch.Tensor:
        x = x + drop_path(self.attn(self.norm1(x), h, w), self.drop_path, self.training)
        return x + drop_path(self.ffn(self.norm2(x), h, w), self.drop_path, self.training)


class MixTransformer(nn.Module):
    def __init__(
        self,
        in_ch: int = 3,
        dims: tuple[int, ...] = (32, 64, 160, 256),
        heads: tuple[int, ...] = (1, 2, 5, 8),
        depths: tuple[int, ...] = (2, 2, 2, 2),
        sr_ratios: tuple[int, ...] = (8, 4, 2, 1),
        mlp_ratio: int = 4,
        drop_path_rate: float = 0.1,
    ):
        super().__init__()
        rates = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        self.embeds, self.stages, self.norms = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        cin, k = in_ch, 0
        for i, (dim, nh, depth, sr) in enumerate(zip(dims, heads, depths, sr_ratios)):
            self.embeds.append(OverlapPatchEmbed(cin, dim, kernel=7 if i == 0 else 3, stride=4 if i == 0 else 2))
            self.stages.append(nn.ModuleList(Block(dim, nh, sr, mlp_ratio, rates[k + j]) for j in range(depth)))
            self.norms.append(nn.LayerNorm(dim))
            cin, k = dim, k + depth

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        feats = []
        for embed, blocks, norm in zip(self.embeds, self.stages, self.norms):
            x, h, w = embed(x)
            for blk in blocks:
                x = blk(x, h, w)
            x = norm(x).transpose(1, 2).reshape(x.shape[0], -1, h, w)
            feats.append(x)
        return feats


class SegFormerCD(nn.Module):
    def __init__(
        self,
        in_ch: int = 3,
        dims: tuple[int, ...] = (32, 64, 160, 256),
        heads: tuple[int, ...] = (1, 2, 5, 8),
        depths: tuple[int, ...] = (2, 2, 2, 2),
        sr_ratios: tuple[int, ...] = (8, 4, 2, 1),
        decoder_dim: int = 256,
        drop_path_rate: float = 0.1,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.encoder = MixTransformer(in_ch, dims, heads, depths, sr_ratios, drop_path_rate=drop_path_rate)
        self.proj = nn.ModuleList(nn.Conv2d(d, decoder_dim, 1) for d in dims)  # per-pixel linear layers
        self.fuse = nn.Sequential(
            nn.Conv2d(len(dims) * decoder_dim, decoder_dim, 1, bias=False),
            nn.BatchNorm2d(decoder_dim),
            nn.ReLU(inplace=True),
        )
        self.dropout = nn.Dropout2d(dropout)
        self.head = nn.Conv2d(decoder_dim, 1, 1)
        self.apply(self._init)

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, nn.Linear):
            nn.init.trunc_normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.LayerNorm):
            nn.init.ones_(m.weight)
            nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Conv2d):
            fan_out = m.kernel_size[0] * m.kernel_size[1] * m.out_channels // m.groups
            nn.init.normal_(m.weight, 0, math.sqrt(2.0 / fan_out))
            if m.bias is not None:
                nn.init.zeros_(m.bias)

    def forward(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        n = a.shape[0]
        feats = self.encoder(torch.cat([a, b], dim=0))  # shared weights, one batch for both dates
        size = feats[0].shape[-2:]
        x = [
            F.interpolate(p(torch.abs(f[:n] - f[n:])), size=size, mode="bilinear", align_corners=False)
            for p, f in zip(self.proj, feats)
        ]
        x = self.head(self.dropout(self.fuse(torch.cat(x[::-1], dim=1))))
        return F.interpolate(x, size=a.shape[-2:], mode="bilinear", align_corners=False).squeeze(1)

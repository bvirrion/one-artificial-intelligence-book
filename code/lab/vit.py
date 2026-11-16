"""A small vision transformer (Book 13 ch. 20; the image encoder of ch. 21, 22 and 28).

An image is cut into patches (lab.denoisers.patchify), each patch is mapped to a vector by one
linear layer, a learned class token goes first, learned position embeddings are added, and
pre-norm encoder blocks with full (not causal) attention follow. features() returns every
token; the class token is features(images)[:, 0]. The last forward's attention weights are
kept per block, for chapter 20's maps.

ViTConfig(size=32, patch=4, channels=3, d=64, heads=4, layers=4, positions=True)
ViT(cfg).features(images (B, C, size, size)) -> (B, 1 + P, d), P = (size / patch) ** 2
"""
from dataclasses import dataclass

import torch
from torch import nn

from lab.attention import MultiHeadAttention
from lab.denoisers import patchify


@dataclass(frozen=True)
class ViTConfig:
    size: int = 32
    patch: int = 4
    channels: int = 3
    d: int = 64
    heads: int = 4
    layers: int = 4
    positions: bool = True

    @property
    def tokens(self):
        return (self.size // self.patch) ** 2


class EncoderBlock(nn.Module):
    """Pre-norm self-attention over all tokens, then a two-layer MLP four times as wide."""

    def __init__(self, d, heads):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.attention = MultiHeadAttention(d, heads)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))
        self.weights = None

    def forward(self, x):
        h = self.norm1(x)
        out, self.weights = self.attention(h, h, h)
        x = x + out
        return x + self.mlp(self.norm2(x))


class ViT(nn.Module):
    def __init__(self, cfg=None):
        super().__init__()
        self.cfg = cfg = cfg or ViTConfig()
        self.embed = nn.Linear(cfg.channels * cfg.patch**2, cfg.d)
        self.cls = nn.Parameter(torch.zeros(1, 1, cfg.d))
        self.position = nn.Parameter(0.02 * torch.randn(1, 1 + cfg.tokens, cfg.d))
        self.blocks = nn.ModuleList(EncoderBlock(cfg.d, cfg.heads) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.d)

    def tokens(self, images):
        """(B, C, H, W) -> (B, P, d): one vector per patch, row by row."""
        return self.embed(patchify(images, self.cfg.patch))

    def features(self, images):
        x = torch.cat([self.cls.expand(len(images), -1, -1), self.tokens(images)], 1)
        if self.cfg.positions:
            x = x + self.position
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def attention_maps(self):
        """The last forward's weights, (layers, B, heads, 1 + P, 1 + P)."""
        return torch.stack([b.weights for b in self.blocks])

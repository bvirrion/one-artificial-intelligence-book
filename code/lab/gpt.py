"""The GPT of Book 5 ch. 8 and 13: pre-normalised blocks of multi-head causal attention, without dropout.

The state_dict holds parameters only, in this layout (b is a block):
    token.weight  position.weight
    blocks.b.norm1.{weight,bias}  blocks.b.attention.{query,key,value,out}.weight
    blocks.b.norm2.{weight,bias}  blocks.b.feed_forward.{0,2}.{weight,bias}
    norm.{weight,bias}  head.weight
"""
from dataclasses import dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class GPTConfig:
    vocab_size: int
    d: int
    heads: int
    layers: int
    block_size: int
    ff_mult: int = 4

    def __post_init__(self):
        if self.d % self.heads:
            raise ValueError(f"d={self.d} does not divide among {self.heads} heads")

    @property
    def head_d(self):
        return self.d // self.heads


def init_weights(module, std=0.02):
    """Normal weights and zero biases for linear maps and embeddings. Norms keep their ones and zeros."""
    if isinstance(module, (nn.Linear, nn.Embedding)):
        nn.init.normal_(module.weight, std=std)
    if isinstance(module, nn.Linear) and module.bias is not None:
        nn.init.zeros_(module.bias)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.query = nn.Linear(cfg.d, cfg.d, bias=False)
        self.key = nn.Linear(cfg.d, cfg.d, bias=False)
        self.value = nn.Linear(cfg.d, cfg.d, bias=False)
        self.out = nn.Linear(cfg.d, cfg.d, bias=False)
        self.heads, self.head_d = cfg.heads, cfg.head_d
        one = torch.ones(cfg.block_size, cfg.block_size, dtype=torch.bool)
        self.register_buffer("future", torch.triu(one, diagonal=1), persistent=False)

    def split(self, x):
        """(B, T, d) -> (B, h, T, d_h)."""
        B, T, _ = x.shape
        return x.view(B, T, self.heads, self.head_d).transpose(1, 2)

    def forward(self, x):
        B, T, d = x.shape
        q, k, v = self.split(self.query(x)), self.split(self.key(x)), self.split(self.value(x))
        scores = q @ k.transpose(-2, -1) / self.head_d**0.5
        scores = scores.masked_fill(self.future[:T, :T], float("-inf"))
        mixed = scores.softmax(dim=-1) @ v
        return self.out(mixed.transpose(1, 2).reshape(B, T, d))


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.d)
        self.attention = CausalSelfAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.d)
        self.feed_forward = nn.Sequential(
            nn.Linear(cfg.d, cfg.ff_mult * cfg.d),
            nn.GELU(),
            nn.Linear(cfg.ff_mult * cfg.d, cfg.d),
        )

    def forward(self, x):
        x = x + self.attention(self.norm1(x))
        return x + self.feed_forward(self.norm2(x))


class GPT(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.cfg = cfg
        self.token = nn.Embedding(cfg.vocab_size, cfg.d)
        self.position = nn.Embedding(cfg.block_size, cfg.d)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.layers))
        self.norm = nn.LayerNorm(cfg.d)
        self.head = nn.Linear(cfg.d, cfg.vocab_size, bias=False)
        self.apply(init_weights)

    def features(self, ids):
        """What the head reads: (B, T) -> (B, T, d)."""
        where = torch.arange(ids.shape[1], device=ids.device)
        x = self.token(ids) + self.position(where)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

    def forward(self, ids):
        return self.head(self.features(ids))

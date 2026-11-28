"""Mechanics behind the answers of Book 21, chapter 2: masks and shifts, positions, norms, whole-model counts, the
memory a training step keeps, and the output layer. Small seeded tensors in float64 unless a precision is the point."""
import math

import numpy as np
import torch
from torch import nn

D64 = torch.float64


# ---------------------------------------------------------------- masks and shifts
def stationary(p: np.ndarray) -> np.ndarray:
    w, v = np.linalg.eig(p.T)
    pi = np.real(v[:, np.argmin(abs(w - 1))])
    return pi / pi.sum()


def conditional_entropy(p: np.ndarray, steps: int) -> float:
    """H(X_{t+steps} | X_t) in nats for a stationary Markov chain with transition matrix p."""
    pi, m = stationary(p), np.linalg.matrix_power(p, steps)
    return float(-(pi[:, None] * m * np.log(m)).sum())


def per_position_loss(t: np.ndarray, floor: float = 2.0, scale: float = 2.0) -> np.ndarray:
    """An assumed loss at position t (0-based), falling with context as scale / sqrt(t + 1) above a floor."""
    return floor + scale / np.sqrt(t + 1)


def causal_pairs(n: int) -> int:
    return n * (n + 1) // 2


def prefix_lm_pairs(prompt: int, answer: int) -> int:
    """Scores computed when the prompt attends to itself in both directions and the answer causally."""
    return prompt * prompt + sum(prompt + i for i in range(1, answer + 1))


# ---------------------------------------------------------------- positions
def rope(x: torch.Tensor, pos: torch.Tensor, base: float = 10_000.0, pairing: str = "half") -> torch.Tensor:
    """Rotary positions on the last dimension. pairing="half" pairs i with i + d/2; "interleaved" pairs 2i with 2i+1."""
    d = x.shape[-1]
    theta = base ** (-torch.arange(0, d // 2, dtype=x.dtype) * 2 / d)
    ang = pos.to(x.dtype)[:, None] * theta[None, :]
    cos, sin = ang.cos(), ang.sin()
    if pairing == "half":
        a, b = x[..., : d // 2], x[..., d // 2 :]
        return torch.cat([a * cos - b * sin, a * sin + b * cos], dim=-1)
    a, b = x[..., 0::2], x[..., 1::2]
    out = torch.empty_like(x)
    out[..., 0::2], out[..., 1::2] = a * cos - b * sin, a * sin + b * cos
    return out


def interleaved_to_half(d: int) -> torch.Tensor:
    """The permutation of a head's dimensions that turns the interleaved pairing into the half pairing."""
    return torch.cat([torch.arange(0, d, 2), torch.arange(1, d, 2)])


def masked_scores(q, k, doc: torch.Tensor) -> torch.Tensor:
    """Causal scores restricted to keys of the same document (doc: the document id of each position)."""
    s = q @ k.T
    t = len(doc)
    keep = torch.tril(torch.ones(t, t, dtype=torch.bool)) & (doc[:, None] == doc[None, :])
    return s.masked_fill(~keep, float("-inf"))


# ---------------------------------------------------------------- norms
def rms_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).mean(-1, keepdim=True) + eps)


def layer_norm(x: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
    mu = x.mean(-1, keepdim=True)
    return (x - mu) / torch.sqrt(((x - mu) ** 2).mean(-1, keepdim=True) + eps)


# ---------------------------------------------------------------- counts
def gpt2_small(vocab=50_257, ctx=1024, d=768, blocks=12) -> int:
    """Parameters of a GPT-2-style model built on the meta device: biases everywhere, two LayerNorms per block, a
    final LayerNorm, learned positions, output tied to the token table."""
    with torch.device("meta"):
        parts = [nn.Embedding(vocab, d), nn.Embedding(ctx, d), nn.LayerNorm(d)]
        for _ in range(blocks):
            parts += [nn.LayerNorm(d), nn.Linear(d, 3 * d), nn.Linear(d, d), nn.LayerNorm(d), nn.Linear(d, 4 * d),
                      nn.Linear(4 * d, d)]
    return sum(p.numel() for m in parts for p in m.parameters())


def gated_count(d, blocks, heads, kv_heads, ff, vocab, tied=False) -> dict:
    """A pre-norm decoder with RMSNorm, grouped key-value heads, a gated feed-forward layer and no biases."""
    dh = d // heads
    attn = 2 * d * d + 2 * d * kv_heads * dh
    mlp = 3 * d * ff
    tables = vocab * d * (1 if tied else 2)
    total = blocks * (attn + mlp + 2 * d) + tables + d
    return {"attention": blocks * attn, "mlp": blocks * mlp, "tables": tables, "total": total}


# ---------------------------------------------------------------- what backward keeps
def saved_elements(module: nn.Module, x: torch.Tensor) -> int:
    """Elements of the distinct tensors autograd saves for backward in one forward pass, parameters excluded."""
    own = {p.untyped_storage().data_ptr() for p in module.parameters()}
    own |= {b.untyped_storage().data_ptr() for b in module.buffers()}
    seen = {}

    def pack(t):
        s = t.untyped_storage()
        if s.data_ptr() not in own:
            seen[s.data_ptr()] = s.nbytes() // t.element_size()
        return t

    with torch.autograd.graph.saved_tensors_hooks(pack, lambda t: t):
        module(x)
    return sum(seen.values())


class GatedBlock(nn.Module):
    """Pre-norm block with RMSNorm, grouped key-value heads (written out, no fused kernel) and a gated MLP."""

    def __init__(self, d, heads, kv_heads, ff):
        super().__init__()
        self.h, self.kv, self.dh = heads, kv_heads, d // heads
        self.norm1, self.norm2 = nn.RMSNorm(d), nn.RMSNorm(d)
        self.q = nn.Linear(d, d, bias=False)
        self.k = nn.Linear(d, kv_heads * self.dh, bias=False)
        self.v = nn.Linear(d, kv_heads * self.dh, bias=False)
        self.o = nn.Linear(d, d, bias=False)
        self.gate, self.up = nn.Linear(d, ff, bias=False), nn.Linear(d, ff, bias=False)
        self.down = nn.Linear(ff, d, bias=False)

    def forward(self, x):
        b, t, d = x.shape
        y = self.norm1(x)
        q = self.q(y).view(b, t, self.h, self.dh).transpose(1, 2)
        k = self.k(y).view(b, t, self.kv, self.dh).transpose(1, 2)
        v = self.v(y).view(b, t, self.kv, self.dh).transpose(1, 2)
        rep = self.h // self.kv
        k, v = k.repeat_interleave(rep, dim=1), v.repeat_interleave(rep, dim=1)
        s = (q @ k.transpose(-2, -1)) / math.sqrt(self.dh)
        s = s.masked_fill(torch.triu(torch.ones(t, t, dtype=torch.bool), 1), float("-inf"))
        x = x + self.o((s.softmax(-1) @ v).transpose(1, 2).reshape(b, t, d))
        y = self.norm2(x)
        return x + self.down(nn.functional.silu(self.gate(y)) * self.up(y))


# ---------------------------------------------------------------- output layer
def label_smoothing_floor(vocab: int, eps: float) -> float:
    """The lowest cross-entropy reachable against targets smoothed with eps spread uniformly over the vocabulary."""
    hit, rest = 1 - eps + eps / vocab, eps / vocab
    return -(hit * math.log(hit) + (vocab - 1) * rest * math.log(rest))


def bf16_logit_kl(centre: float, spread: float, vocab: int = 32_000, seed: int = 0) -> float:
    """KL (nats) from the float64 softmax to the softmax of the same logits rounded to bfloat16."""
    g = torch.Generator().manual_seed(seed)
    z = centre + spread * torch.randn(vocab, generator=g, dtype=D64)
    p = z.softmax(-1)
    r = z.to(torch.bfloat16).to(D64).log_softmax(-1)
    return float((p * (p.log() - r)).sum())

"""Modern parts for the lab's GPT (Book 5 ch. 14, 16, 18, 20). Not the base model: lab/gpt.py stays as it is.

Ch. 14: RMSNorm, SwiGLU, the SwiGLU width that matches a GELU network's parameters, and head tying.
Ch. 16: band_mask and GroupedAttention (multi-query, grouped-query and sliding-window attention).
"""
import torch
import torch.nn.functional as F
from torch import nn


class RMSNorm(nn.Module):
    """x / sqrt(mean(x^2) + eps) times a gain: LayerNorm without the mean and without the shift."""

    def __init__(self, d, eps=1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(d))

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + self.eps) * self.weight


class SwiGLU(nn.Module):
    """down(SiLU(gate(x)) * up(x)): a gated feed-forward network, three matrices and no biases."""

    def __init__(self, d, hidden):
        super().__init__()
        self.gate = nn.Linear(d, hidden, bias=False)
        self.up = nn.Linear(d, hidden, bias=False)
        self.down = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


def swiglu_hidden(d, ff_mult=4):
    """The width at which SwiGLU's three d x hidden matrices hold as many weights as two of d x ff_mult d."""
    return round(2 * ff_mult * d / 3)


def tie_head(model):
    """Make the head use the token table's matrix: one tensor, read by both. Shapes must agree."""
    if model.head.weight.shape != model.token.weight.shape:
        raise ValueError(f"head {tuple(model.head.weight.shape)} and token table "
                         f"{tuple(model.token.weight.shape)} differ")
    model.head.weight = model.token.weight
    return model


def band_mask(T, window=None):
    """True where attention is blocked: the future, and with a window w, every position w or more steps back."""
    back = torch.arange(T)[:, None] - torch.arange(T)[None, :]
    blocked = back < 0
    if window is not None:
        blocked = blocked | (back >= window)
    return blocked


class GroupedAttention(nn.Module):
    """Causal attention in which h query heads share g key-value heads, each shared by h / g queries.

    g = h is the lab's multi-head attention, g = 1 multi-query attention. With a window w, each position attends to
    itself and the w - 1 positions before it.
    """

    def __init__(self, cfg, groups, window=None):
        super().__init__()
        if cfg.heads % groups:
            raise ValueError(f"{cfg.heads} heads do not split into {groups} groups")
        self.heads, self.groups, self.head_d = cfg.heads, groups, cfg.head_d
        self.query = nn.Linear(cfg.d, cfg.d, bias=False)
        self.key = nn.Linear(cfg.d, groups * cfg.head_d, bias=False)
        self.value = nn.Linear(cfg.d, groups * cfg.head_d, bias=False)
        self.out = nn.Linear(cfg.d, cfg.d, bias=False)
        self.register_buffer("blocked", band_mask(cfg.block_size, window), persistent=False)

    def forward(self, x):
        B, T, d = x.shape
        q = self.query(x).view(B, T, self.heads, self.head_d).transpose(1, 2)
        k = self.key(x).view(B, T, self.groups, self.head_d).transpose(1, 2)
        v = self.value(x).view(B, T, self.groups, self.head_d).transpose(1, 2)
        k = k.repeat_interleave(self.heads // self.groups, dim=1)  # (B, g, T, d_h) -> (B, h, T, d_h)
        v = v.repeat_interleave(self.heads // self.groups, dim=1)
        scores = q @ k.transpose(-2, -1) / self.head_d**0.5
        scores = scores.masked_fill(self.blocked[:T, :T], float("-inf"))
        return self.out((scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, T, d))


class MoEFeedForward(nn.Module):
    """A mixture of experts in place of a block's feed-forward network (ch. 18).

    A router sends each token to top_k of `experts` small GELU networks and adds
    their outputs, weighted by its renormalised probabilities. Each expert is 1/top_k
    as wide as the dense network, so a token does the dense block's work. After a
    forward, self.aux is aux_coef times the balancing loss and self.load each
    expert's share of the routed slots.
    """

    def __init__(self, cfg, experts=16, top_k=2, aux_coef=0.01, hidden=None):
        super().__init__()
        hidden = hidden or cfg.ff_mult * cfg.d // top_k
        self.top_k, self.aux_coef = top_k, aux_coef
        self.router = nn.Linear(cfg.d, experts, bias=False)
        self.experts = nn.ModuleList(
            nn.Sequential(nn.Linear(cfg.d, hidden), nn.GELU(), nn.Linear(hidden, cfg.d))
            for _ in range(experts))

    def forward(self, x):
        flat = x.reshape(-1, x.shape[-1])  # (N, d): routing ignores where a token sits
        probs = self.router(flat).softmax(-1)  # (N, E)
        weight, chosen = probs.topk(self.top_k, dim=-1)  # (N, k) each
        weight = weight / weight.sum(-1, keepdim=True)
        out = torch.zeros_like(flat)
        for e, expert in enumerate(self.experts):
            token, slot = (chosen == e).nonzero(as_tuple=True)  # who chose e, which slot
            if len(token):
                out.index_add_(0, token, expert(flat[token]) * weight[token, slot, None])
        share = F.one_hot(chosen, len(self.experts)).float().mean((0, 1))  # sums to 1
        self.load = share.detach()
        self.aux = self.aux_coef * len(self.experts) * (share * probs.mean(0)).sum()
        return out.reshape(x.shape)


# Ch. 20. Imported here, not at the top, so that the line numbers chapters 14-18 print hold.
from dataclasses import dataclass  # noqa: E402

from lab.gpt import GPT, GPTConfig, init_weights  # noqa: E402


def rotary(x, base=10000.0):
    """Rotary positions (ch. 9) on (B, h, T, d_h): pair (2i, 2i + 1) turns by t base^(-2i/d_h)."""
    T, d_h = x.shape[-2], x.shape[-1]
    freq = base ** (-torch.arange(0, d_h, 2, device=x.device) / d_h)
    angles = torch.arange(T, device=x.device)[:, None] * freq[None, :]  # (T, d_h / 2)
    even, odd = x[..., 0::2], x[..., 1::2]
    cos, sin = angles.cos(), angles.sin()
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1).flatten(-2)


class RotaryAttention(GroupedAttention):
    """GroupedAttention with rotary positions on queries and keys (ch. 20)."""

    def forward(self, x):
        B, T, d = x.shape
        q = rotary(self.query(x).view(B, T, self.heads, self.head_d).transpose(1, 2))
        k = rotary(self.key(x).view(B, T, self.groups, self.head_d).transpose(1, 2))
        v = self.value(x).view(B, T, self.groups, self.head_d).transpose(1, 2)
        k = k.repeat_interleave(self.heads // self.groups, dim=1)
        v = v.repeat_interleave(self.heads // self.groups, dim=1)
        scores = q @ k.transpose(-2, -1) / self.head_d**0.5
        scores = scores.masked_fill(self.blocked[:T, :T], float("-inf"))
        return self.out((scores.softmax(dim=-1) @ v).transpose(1, 2).reshape(B, T, d))


@dataclass(frozen=True)
class ModernConfig(GPTConfig):
    """GPTConfig and five choices (ch. 20); the defaults build the lab's GPT exactly."""
    norm: str = "layer"  # or "rms"
    ff: str = "gelu"  # or "swiglu", at the GELU network's parameters
    tie: bool = False  # head and token table one matrix
    position: str = "learned"  # or "rotary": no table
    groups: int | None = None  # key-value heads; None: one per query head

    def __post_init__(self):
        super().__post_init__()
        if self.norm not in ("layer", "rms") or self.ff not in ("gelu", "swiglu"):
            raise ValueError(f"norm={self.norm!r}, ff={self.ff!r}")
        if self.position not in ("learned", "rotary"):
            raise ValueError(f"position={self.position!r}")


class ModernGPT(GPT):
    """The lab's GPT with the parts a ModernConfig asks for. Not the base model (ch. 20).

    The GPT is built first and parts are replaced after, so the plain choices give the
    lab's GPT draw for draw, and each new part draws its weights after the old ones.
    """

    def __init__(self, cfg: ModernConfig):
        super().__init__(cfg)
        groups = cfg.groups or cfg.heads
        for block in self.blocks:
            if cfg.norm == "rms":
                block.norm1, block.norm2 = RMSNorm(cfg.d), RMSNorm(cfg.d)
            if cfg.ff == "swiglu":
                block.feed_forward = SwiGLU(cfg.d, swiglu_hidden(cfg.d, cfg.ff_mult))
                block.feed_forward.apply(init_weights)
            if groups != cfg.heads or cfg.position == "rotary":
                kind = RotaryAttention if cfg.position == "rotary" else GroupedAttention
                block.attention = kind(cfg, groups)
                block.attention.apply(init_weights)
        if cfg.norm == "rms":
            self.norm = RMSNorm(cfg.d)
        if cfg.position == "rotary":
            del self.position
        if cfg.tie:
            tie_head(self)

    def features(self, ids):
        if self.cfg.position == "learned":
            return super().features(ids)
        x = self.token(ids)
        for block in self.blocks:
            x = block(x)
        return self.norm(x)

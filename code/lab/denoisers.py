"""Denoising networks for diffusion and flow matching (Book 12, ch. 12, 15, 20 and 21).

Every model is called model(x, t, cond=None) and returns a tensor shaped like x, with t a float
tensor (B,) in [0, 1]. A model takes one kind of condition, fixed when it is built:
  num_classes > 0   cond is a long tensor (B,) of class ids; id num_classes means no class;
  cond_dim > 0      cond is a float tensor (B, cond_dim); the zero vector means no condition;
  context_dim > 0   cond is a Context(tokens (B, L, context_dim), mask (B, L), True = a real
                    token), read by cross-attention; a learned null token is always readable.
model.null_cond(n) returns the "no condition" value for n examples. Building a model draws its
weights from its own seed and leaves the global random state as it was.
"""
import math
from typing import NamedTuple

import torch
import torch.nn.functional as F
from torch import nn

from lab.attention import MultiHeadAttention


class Context(NamedTuple):
    tokens: torch.Tensor  # (B, L, context_dim)
    mask: torch.Tensor  # (B, L) bool, True where a token is real


def time_embedding(t, dim, scale=1000.0, max_period=10000.0):
    """Sines and cosines of scale * t at dim / 2 frequencies -> (B, dim). dim must be even."""
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float32) / half)
    angles = scale * t.float()[:, None] * freqs[None]
    return torch.cat([angles.sin(), angles.cos()], dim=1)


def drop_cond(cond, null, drop):
    """cond with the rows where drop (B,) is True replaced by "no condition".

    A Context is dropped by masking all its tokens; a tensor by taking the rows of null.
    """
    if cond is None:
        return None
    if isinstance(cond, Context):
        keep = ~drop
        return Context(cond.tokens * keep[:, None, None], cond.mask & keep[:, None])
    return torch.where(drop.view(-1, *[1] * (cond.ndim - 1)), null, cond)


def take(cond, idx):
    """Rows idx of a condition: a tensor, a Context or None."""
    if cond is None:
        return None
    if isinstance(cond, Context):
        return Context(cond.tokens[idx], cond.mask[idx])
    return cond[idx]


def _seeded(seed, build):
    """Run build() with the global generator at seed, then put the global state back."""
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        return build()


class Conditioning(nn.Module):
    """Time embedding plus a class or vector embedding, as one vector of width out."""

    def __init__(self, out, time_dim, num_classes=0, cond_dim=0):
        super().__init__()
        self.time_dim, self.num_classes, self.cond_dim = time_dim, num_classes, cond_dim
        self.time = nn.Sequential(nn.Linear(time_dim, out), nn.SiLU(), nn.Linear(out, out))
        if num_classes:
            self.classes = nn.Embedding(num_classes + 1, out)  # the last row is "no class"
        if cond_dim:
            self.vector = nn.Sequential(nn.Linear(cond_dim, out), nn.SiLU(), nn.Linear(out, out))

    def forward(self, t, cond=None):
        e = self.time(time_embedding(t, self.time_dim))
        if self.num_classes and cond is not None:
            e = e + self.classes(cond)
        if self.cond_dim and cond is not None:
            e = e + self.vector(cond)
        return e


def _null(model, n):
    if model.context_dim:
        return Context(torch.zeros(n, 1, model.context_dim), torch.zeros(n, 1, dtype=torch.bool))
    if model.num_classes:
        return torch.full((n,), model.num_classes, dtype=torch.long)
    if model.cond_dim:
        return torch.zeros(n, model.cond_dim)
    return None


def _one_kind(num_classes, cond_dim, context_dim):
    if sum(bool(v) for v in (num_classes, cond_dim, context_dim)) > 1:
        raise ValueError("a model takes one kind of condition: classes, a vector or a context")


class MLPDenoiser(nn.Module):
    """Residual MLP for points and vectors: x (B, *shape) with dim = prod(shape) numbers."""

    def __init__(self, dim, width=256, depth=4, time_dim=64, num_classes=0, cond_dim=0,
                 seed=0):
        super().__init__()
        _one_kind(num_classes, cond_dim, 0)
        self.dim, self.num_classes, self.cond_dim, self.context_dim = dim, num_classes, cond_dim, 0

        def build():
            self.embed = Conditioning(width, time_dim, num_classes, cond_dim)
            self.inp = nn.Linear(dim, width)
            self.blocks = nn.ModuleList(
                nn.ModuleDict(dict(h=nn.Linear(width, width), e=nn.Linear(width, width),
                                   out=nn.Linear(width, width))) for _ in range(depth))
            self.out = nn.Linear(width, dim)
        _seeded(seed, build)

    def null_cond(self, n):
        return _null(self, n)

    def forward(self, x, t, cond=None):
        e = self.embed(t, cond)
        h = self.inp(x.reshape(len(x), self.dim))
        for b in self.blocks:
            h = h + b["out"](F.silu(b["h"](F.silu(h)) + b["e"](e)))
        return self.out(F.silu(h)).reshape(x.shape)


def _repeat_cond(cond, f):
    """Each condition row repeated f times in a row, to follow frames folded into the batch."""
    if cond is None:
        return None
    if isinstance(cond, Context):
        return Context(cond.tokens.repeat_interleave(f, 0), cond.mask.repeat_interleave(f, 0))
    return cond.repeat_interleave(f, 0)


def _groups(groups, channels):
    return math.gcd(groups, channels)


class CrossAttention(nn.Module):
    """Queries from x (B, N, d) read a Context; a learned null token is always one of the keys.

    The null token keeps a fully masked context (a dropped caption) from giving NaN: the query
    then reads the null token alone.
    """

    def __init__(self, d, context_dim, heads):
        super().__init__()
        self.proj = nn.Linear(context_dim, d)
        self.null = nn.Parameter(torch.zeros(1, 1, d))
        self.attn = MultiHeadAttention(d, heads)

    def forward(self, x, context):
        B = len(x)
        keys = torch.cat([self.null.expand(B, 1, -1), self.proj(context.tokens)], dim=1)
        mask = torch.cat([torch.ones(B, 1, dtype=torch.bool), context.mask.bool()], dim=1)
        out, _ = self.attn(x, keys, keys, mask[:, None, None, :])
        return out


class ResBlock(nn.Module):
    """GroupNorm, SiLU, conv; the embedding sets a scale and a shift; GroupNorm, SiLU, conv."""

    def __init__(self, cin, cout, emb, groups, dims):
        super().__init__()
        Conv = nn.Conv2d if dims == 2 else nn.Conv1d
        self.norm1 = nn.GroupNorm(_groups(groups, cin), cin)
        self.conv1 = Conv(cin, cout, 3, padding=1)
        self.film = nn.Linear(emb, 2 * cout)
        self.norm2 = nn.GroupNorm(_groups(groups, cout), cout)
        self.conv2 = Conv(cout, cout, 3, padding=1)
        nn.init.zeros_(self.conv2.weight)
        nn.init.zeros_(self.conv2.bias)
        self.skip = Conv(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.film(F.silu(e)).chunk(2, dim=1)
        shape = (len(x), -1) + (1,) * (x.ndim - 2)
        h = self.norm2(h) * (1 + scale.view(shape)) + shift.view(shape)
        return self.skip(x) + self.conv2(F.silu(h))


class AttnBlock(nn.Module):
    """Self-attention over the positions of a feature map, then cross-attention if asked."""

    def __init__(self, ch, heads, groups, context_dim=0):
        super().__init__()
        self.norm = nn.GroupNorm(_groups(groups, ch), ch)
        self.attn = MultiHeadAttention(ch, heads)
        self.cross = CrossAttention(ch, context_dim, heads) if context_dim else None
        if self.cross is not None:
            self.norm_c = nn.LayerNorm(ch)

    def forward(self, x, context=None):
        B, C = x.shape[:2]
        tokens = self.norm(x).reshape(B, C, -1).transpose(1, 2)  # (B, positions, C)
        h = tokens + self.attn(tokens, tokens, tokens)[0]
        if self.cross is not None and context is not None:
            h = h + self.cross(self.norm_c(h), context)
        return x + (h - tokens).transpose(1, 2).reshape(x.shape)


class UNet(nn.Module):
    """A small U-Net for images (dims=2, (B, C, H, W)) or sequences (dims=1, (B, C, L)).

    Each level has `blocks` residual blocks at base * mults[i] channels, with attention where
    attention[i]; a strided convolution halves the size between levels, and a nearest-neighbour
    upsample with a convolution doubles it back (no transposed convolution). The up path
    concatenates the matching down-path features. Sizes that are not a multiple of
    2 ** (levels - 1) are zero-padded and the output cropped back. A clip (B, F, C, H, W) is
    denoised frame by frame: its frames are folded into the batch.
    """

    def __init__(self, in_channels, out_channels=None, base=32, mults=(1, 2), blocks=1,
                 attention=(False, True), dims=2, groups=8, time_dim=None, num_classes=0,
                 cond_dim=0, context_dim=0, heads=4, seed=0):
        super().__init__()
        _one_kind(num_classes, cond_dim, context_dim)
        if len(attention) != len(mults):
            raise ValueError("attention needs one flag per level")
        self.num_classes, self.cond_dim, self.context_dim = num_classes, cond_dim, context_dim
        self.dims, self.levels = dims, len(mults)
        self.in_channels = in_channels
        out_channels = out_channels or in_channels
        Conv = nn.Conv2d if dims == 2 else nn.Conv1d
        emb = 4 * base

        def build():
            self.embed = Conditioning(emb, time_dim or base, num_classes, cond_dim)
            self.inp = Conv(in_channels, base, 3, padding=1)
            chs = [base * m for m in mults]
            self.down, self.down_attn, self.downsample = nn.ModuleList(), nn.ModuleList(), \
                nn.ModuleList()
            ch = base
            for i, c in enumerate(chs):
                for _ in range(blocks):
                    self.down.append(ResBlock(ch, c, emb, groups, dims))
                    self.down_attn.append(AttnBlock(c, heads, groups, context_dim)
                                          if attention[i] else nn.Identity())
                    ch = c
                if i < self.levels - 1:
                    self.downsample.append(Conv(c, c, 3, stride=2, padding=1))
            self.mid1 = ResBlock(ch, ch, emb, groups, dims)
            self.mid_attn = AttnBlock(ch, heads, groups, context_dim)
            self.mid2 = ResBlock(ch, ch, emb, groups, dims)
            self.up, self.up_attn, self.upsample = nn.ModuleList(), nn.ModuleList(), \
                nn.ModuleList()
            for i in reversed(range(self.levels)):
                c = chs[i]
                for _ in range(blocks):
                    self.up.append(ResBlock(ch + c, c, emb, groups, dims))
                    self.up_attn.append(AttnBlock(c, heads, groups, context_dim)
                                        if attention[i] else nn.Identity())
                    ch = c
                if i > 0:
                    self.upsample.append(Conv(c, chs[i - 1], 3, padding=1))
                    ch = chs[i - 1]
            self.out_norm = nn.GroupNorm(_groups(groups, ch), ch)
            self.out = Conv(ch, out_channels, 3, padding=1)
            nn.init.zeros_(self.out.weight)
            nn.init.zeros_(self.out.bias)
        self.blocks = blocks
        _seeded(seed, build)

    def null_cond(self, n):
        return _null(self, n)

    def _attend(self, block, h, context):
        return block(h, context) if isinstance(block, AttnBlock) else block(h)

    def forward(self, x, t, cond=None):
        if x.ndim == self.dims + 3:  # a clip: fold the frames into the batch
            B, f = x.shape[:2]
            out = self.forward(x.flatten(0, 1), t.repeat_interleave(f), _repeat_cond(cond, f))
            return out.view(x.shape)
        sizes = x.shape[2:]
        m = 2 ** (self.levels - 1)
        pad = [(-s) % m for s in sizes]
        if any(pad):
            x = F.pad(x, [p for q in reversed(pad) for p in (0, q)])
        context = cond if self.context_dim else None
        e = self.embed(t, None if self.context_dim else cond)
        h = self.inp(x)
        skips, k = [], 0
        for i in range(self.levels):
            for _ in range(self.blocks):
                h = self._attend(self.down_attn[k], self.down[k](h, e), context)
                skips.append(h)
                k += 1
            if i < self.levels - 1:
                h = self.downsample[i](h)
        h = self.mid2(self._attend(self.mid_attn, self.mid1(h, e), context), e)
        k, u = 0, 0
        for i in reversed(range(self.levels)):
            for _ in range(self.blocks):
                h = self.up[k](torch.cat([h, skips.pop()], dim=1), e)
                h = self._attend(self.up_attn[k], h, context)
                k += 1
            if i > 0:
                h = self.upsample[u](F.interpolate(h, scale_factor=2, mode="nearest"))
                u += 1
        h = self.out(F.silu(self.out_norm(h)))
        crop = tuple(slice(0, s) for s in sizes)
        return h[(slice(None), slice(None)) + crop]


def patchify(x, p):
    """(B, C, H, W) -> (B, H/p * W/p, C*p*p), or (B, C, L) -> (B, L/p, C*p); row-major patches."""
    if x.ndim == 3:
        B, C, L = x.shape
        return x.view(B, C, L // p, p).permute(0, 2, 1, 3).reshape(B, L // p, C * p)
    B, C, H, W = x.shape
    x = x.view(B, C, H // p, p, W // p, p).permute(0, 2, 4, 1, 3, 5)
    return x.reshape(B, (H // p) * (W // p), C * p * p)


def unpatchify(tokens, p, C, size):
    """The inverse of patchify; size is (H, W) or (L,)."""
    B = len(tokens)
    if len(size) == 1:
        (L,) = size
        return tokens.view(B, L // p, C, p).permute(0, 2, 1, 3).reshape(B, C, L)
    H, W = size
    x = tokens.view(B, H // p, W // p, C, p, p).permute(0, 3, 1, 4, 2, 5)
    return x.reshape(B, C, H, W)


def modulate(x, shift, scale):
    return x * (1 + scale[:, None]) + shift[:, None]


class DiTBlock(nn.Module):
    """A transformer block whose norms the condition c (B, d) shifts, scales and gates.

    With ada_zero the map from c starts at zero, so every gate starts closed and the block
    starts as the identity; without it the gates are fixed at one.
    """

    def __init__(self, d, heads, cond_dim, context_dim=0, mlp_ratio=4, ada_zero=True):
        super().__init__()
        self.ada_zero = ada_zero
        self.norm1 = nn.LayerNorm(d, elementwise_affine=False)
        self.attn = MultiHeadAttention(d, heads)
        self.cross = CrossAttention(d, context_dim, heads) if context_dim else None
        if self.cross is not None:
            self.norm_c = nn.LayerNorm(d)
        self.norm2 = nn.LayerNorm(d, elementwise_affine=False)
        self.mlp = nn.Sequential(nn.Linear(d, mlp_ratio * d), nn.GELU(approximate="tanh"),
                                 nn.Linear(mlp_ratio * d, d))
        self.ada = nn.Linear(cond_dim, 6 * d)
        if ada_zero:
            nn.init.zeros_(self.ada.weight)
            nn.init.zeros_(self.ada.bias)

    def forward(self, x, c, context=None):
        sa, ca, ga, sm, cm, gm = self.ada(F.silu(c)).chunk(6, dim=1)
        if not self.ada_zero:
            ga, gm = torch.ones_like(ga), torch.ones_like(gm)
        h = modulate(self.norm1(x), sa, ca)
        x = x + ga[:, None] * self.attn(h, h, h)[0]
        if self.cross is not None and context is not None:
            x = x + self.cross(self.norm_c(x), context)
        return x + gm[:, None] * self.mlp(modulate(self.norm2(x), sm, cm))


class DiT(nn.Module):
    """A diffusion transformer on patches of an image (dims=2) or a sequence (dims=1).

    size is the side of a square image, an (H, W) pair, or the length L. A clip
    (B, F, C, H, W) needs frames=F: it becomes F * N tokens, each with its patch position plus
    its frame position. The time and a class or vector condition set the adaLN modulation of
    every block; a Context is read by cross-attention. The output layer starts at zero.
    """

    def __init__(self, in_channels, size, patch=2, d=128, heads=4, layers=4, mlp_ratio=4,
                 dims=2, num_classes=0, cond_dim=0, context_dim=0, out_channels=None,
                 ada_zero=True, frames=1, time_dim=256, seed=0):
        super().__init__()
        _one_kind(num_classes, cond_dim, context_dim)
        self.num_classes, self.cond_dim, self.context_dim = num_classes, cond_dim, context_dim
        if isinstance(size, int):
            size = (size, size) if dims == 2 else (size,)
        self.size, self.dims, self.patch, self.frames = tuple(size), dims, patch, frames
        if len(self.size) != dims or any(s % patch for s in self.size):
            raise ValueError(f"size {size} does not fit dims={dims} and patch {patch}")
        self.in_channels = in_channels
        self.out_channels = out_channels or in_channels
        self.tokens = math.prod(s // patch for s in self.size)
        width = patch ** dims

        def build():
            self.embed = Conditioning(d, time_dim, num_classes, cond_dim)
            self.patch_in = nn.Linear(in_channels * width, d)
            self.pos = nn.Parameter(0.02 * torch.randn(1, self.tokens, d))
            self.frame_pos = nn.Parameter(0.02 * torch.randn(frames, 1, d)) if frames > 1 \
                else None
            self.blocks = nn.ModuleList(DiTBlock(d, heads, d, context_dim, mlp_ratio, ada_zero)
                                        for _ in range(layers))
            self.final_norm = nn.LayerNorm(d, elementwise_affine=False)
            self.final_ada = nn.Linear(d, 2 * d)
            self.patch_out = nn.Linear(d, self.out_channels * width)
            for layer in (self.final_ada, self.patch_out):
                nn.init.zeros_(layer.weight)
                nn.init.zeros_(layer.bias)
        _seeded(seed, build)

    def null_cond(self, n):
        return _null(self, n)

    def forward(self, x, t, cond=None):
        clip = x.ndim == self.dims + 3
        if clip and x.shape[1] != self.frames:
            raise ValueError(f"built for {self.frames} frames, got {x.shape[1]}")
        B = len(x)
        frames = x.flatten(0, 1) if clip else x
        h = self.patch_in(patchify(frames, self.patch)) + self.pos  # (B*F, N, d)
        if clip:
            h = h.view(B, self.frames, self.tokens, -1)
            if self.frame_pos is not None:
                h = h + self.frame_pos[None]
            h = h.reshape(B, self.frames * self.tokens, -1)
        context = cond if self.context_dim else None
        c = self.embed(t, None if self.context_dim else cond)
        for block in self.blocks:
            h = block(h, c, context)
        shift, scale = self.final_ada(F.silu(c)).chunk(2, dim=1)
        h = self.patch_out(modulate(self.final_norm(h), shift, scale))
        if clip:
            h = h.reshape(B * self.frames, self.tokens, -1)
        out = unpatchify(h, self.patch, self.out_channels, self.size)
        return out.view(x.shape[:-self.dims - 1] + out.shape[1:]) if clip else out

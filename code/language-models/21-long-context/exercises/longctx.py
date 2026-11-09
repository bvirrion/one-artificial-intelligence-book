"""Chapter 21's attention designs for long windows, all with rotary positions, built into the lab's GPT.

full        every earlier position: T x T scores (the lab's RotaryAttention)
window      the w positions up to and including its own: T x 2w scores, computed block by block
sparse      the window, plus the last c positions of every block of w (the "fixed" pattern of sparse transformers)
compressed  the window, plus one learned summary of each block of w that has ended: a weighted sum of its keys and
            its values, as a Linformer projection restricted to the past
linformer   the published projection over the whole window, k x T: not causal (s07, s08)
"""
import torch
import torch.nn.functional as F
from lab.gpt import init_weights
from lab.modern import GroupedAttention, ModernConfig, ModernGPT, rotary
from torch import nn

DESIGNS = ("full", "window", "sparse", "compressed")


def rotary_at(x, positions, base=10000.0):
    """rotary() with the positions given: positions * scale reads a long window at the angles of a short one."""
    d_h = x.shape[-1]
    freq = base ** (-torch.arange(0, d_h, 2, device=x.device) / d_h)
    angles = positions[:, None] * freq[None, :]
    even, odd = x[..., 0::2], x[..., 1::2]
    cos, sin = angles.cos(), angles.sin()
    return torch.stack([even * cos - odd * sin, even * sin + odd * cos], dim=-1).flatten(-2)


class BlockLocal(GroupedAttention):
    """Each query reads its own block of w and the block before, masked to the w positions up to its own, plus a
    design's extra keys: none (window), the last c positions of each block (sparse), or a learned summary of each
    block (compressed). No extra key is read before its last token: a cell from where it lies outside the window,
    a summary from the end of its block."""

    def __init__(self, cfg, design="window", w=64, c=8):
        super().__init__(cfg, cfg.heads)
        if cfg.block_size % w:
            raise ValueError(f"block_size {cfg.block_size} is not a multiple of w={w}")
        self.design, self.w, self.c = design, w, c
        if design == "compressed":
            self.mix_k = nn.Parameter(torch.full((w,), 1 / w))  # starts as the block's mean
            self.mix_v = nn.Parameter(torch.full((w,), 1 / w))
        i, j = torch.arange(w)[:, None], torch.arange(2 * w)[None, :]
        self.register_buffer("local_ok", (j > i) & (j <= i + w), persistent=False)  # key j of [previous, own]

    def extra(self, k, v):
        """The design's extra keys and values, (B, h, G, d_h), and the position of each one's last token."""
        B, h, T, d_h = k.shape
        w, nb = self.w, T // self.w
        if self.design == "sparse":
            pos = torch.arange(T)[(torch.arange(T) % w) >= w - self.c]
            return k[:, :, pos], v[:, :, pos], pos
        if self.design == "compressed":
            kb, vb = k.view(B, h, nb, w, d_h), v.view(B, h, nb, w, d_h)
            return (torch.einsum("bhnwd,w->bhnd", kb, self.mix_k), torch.einsum("bhnwd,w->bhnd", vb, self.mix_v),
                    torch.arange(nb) * w + w - 1)
        return None

    def forward(self, x):
        B, T, d = x.shape
        h, w, d_h = self.heads, self.w, self.head_d
        if T % w:
            raise ValueError(f"a window of {T} tokens is not a multiple of w={w}")
        nb = T // w
        q = rotary(self.query(x).view(B, T, h, d_h).transpose(1, 2))
        k = rotary(self.key(x).view(B, T, h, d_h).transpose(1, 2))
        v = self.value(x).view(B, T, h, d_h).transpose(1, 2)
        qb, kb, vb = (t.reshape(B, h, nb, w, d_h) for t in (q, k, v))
        pad = torch.zeros_like(kb[:, :, :1])
        k2 = torch.cat([torch.cat([pad, kb[:, :, :-1]], 2), kb], 3)  # (B, h, nb, 2w, d_h): previous block, own
        v2 = torch.cat([torch.cat([pad, vb[:, :, :-1]], 2), vb], 3)
        scores = qb @ k2.transpose(-2, -1) / d_h**0.5  # (B, h, nb, w, 2w)
        ok = self.local_ok.expand(nb, w, 2 * w).clone()
        ok[0, :, :w] = False  # the first block has no block before it
        scores = scores.masked_fill(~ok, float("-inf"))
        more = self.extra(k, v)
        if more is None:
            return self.out((scores.softmax(-1) @ v2).reshape(B, h, T, d_h).transpose(1, 2).reshape(B, T, d))
        ke, ve, last = more
        qpos = torch.arange(T)[:, None]
        allowed = last[None, :] <= qpos  # a summary once its block has ended; a cell once it is in the past
        if self.design == "sparse":
            allowed &= qpos - last[None, :] >= w  # and outside the window, which reads it already
        extra = (q @ ke.transpose(-2, -1) / d_h**0.5).masked_fill(~allowed, float("-inf"))
        both = torch.cat([scores, extra.view(B, h, nb, w, -1)], -1).softmax(-1)
        out = both[..., : 2 * w] @ v2 + both[..., 2 * w :] @ ve[:, :, None]
        return self.out(out.reshape(B, h, T, d_h).transpose(1, 2).reshape(B, T, d))


class Linformer(GroupedAttention):
    """Keys and values projected along the window by learned k x T matrices, as published for encoders: every
    projected key mixes every position, so no mask can keep a query from the future."""

    def __init__(self, cfg, k=16):
        super().__init__(cfg, cfg.heads)
        self.E = nn.Parameter(torch.randn(k, cfg.block_size) / cfg.block_size**0.5)
        self.F = nn.Parameter(torch.randn(k, cfg.block_size) / cfg.block_size**0.5)

    def forward(self, x):
        B, T, d = x.shape
        h, d_h = self.heads, self.head_d
        q = rotary(self.query(x).view(B, T, h, d_h).transpose(1, 2))
        k = rotary(self.key(x).view(B, T, h, d_h).transpose(1, 2))
        v = self.value(x).view(B, T, h, d_h).transpose(1, 2)
        kp, vp = self.E[:, :T] @ k, self.F[:, :T] @ v  # (B, h, k, d_h)
        att = (q @ kp.transpose(-2, -1) / d_h**0.5).softmax(-1)
        return self.out((att @ vp).transpose(1, 2).reshape(B, T, d))


class Scaled(GroupedAttention):
    """Full causal attention with rotary angles at positions * scale: scale < 1 is position interpolation."""

    def __init__(self, cfg, scale=1.0):
        super().__init__(cfg, cfg.heads)
        self.scale = scale

    def forward(self, x):
        B, T, d = x.shape
        h, d_h = self.heads, self.head_d
        pos = torch.arange(T, dtype=torch.float32) * self.scale
        q = rotary_at(self.query(x).view(B, T, h, d_h).transpose(1, 2), pos)
        k = rotary_at(self.key(x).view(B, T, h, d_h).transpose(1, 2), pos)
        v = self.value(x).view(B, T, h, d_h).transpose(1, 2)
        future = torch.ones(T, T, dtype=torch.bool).triu(1)
        scores = (q @ k.transpose(-2, -1) / d_h**0.5).masked_fill(future, float("-inf"))
        return self.out((scores.softmax(-1) @ v).transpose(1, 2).reshape(B, T, d))


def allowed(design, T, w=64, c=8):
    """(T, T) booleans: which key positions each query position reads, for full, window and sparse."""
    i, j = torch.arange(T)[:, None], torch.arange(T)[None, :]
    past = j <= i
    if design == "full":
        return past
    local = past & (i - j < w)
    if design == "window":
        return local
    if design == "sparse":
        return local | (past & (j % w >= w - c) & (i - j >= w))
    raise ValueError(f"no dense mask for {design!r}")


def config(T):
    """The chapter's model: the lab's GPT at d = 64, h = 4, N = 2 with rotary positions, for windows of T."""
    return ModernConfig(528, 64, 4, 2, T, position="rotary")


def build(design, T, **kw):
    """The chapter's model with one attention design in every block."""
    model = ModernGPT(config(T))
    for block in model.blocks:
        if design == "linformer":
            block.attention = Linformer(model.cfg, **kw)
        elif design != "full":
            block.attention = BlockLocal(model.cfg, design, **kw)
        block.attention.apply(init_weights)
    return model


def retarget(model, T, scale=1.0):
    """The same weights read at another window length T: rotary angles at positions * scale, every block full."""
    cfg = config(T)
    new = ModernGPT(cfg)
    for block in new.blocks:
        block.attention = Scaled(cfg, scale)
    new.load_state_dict(model.state_dict())
    return new


def loss_by_position(model, data, T, n=64, seed=0):
    """Mean loss at each position of n random windows of T: (T,)."""
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(len(data) - T - 1, (n,), generator=g)
    x = torch.stack([data[s : s + T] for s in starts.tolist()])
    y = torch.stack([data[s + 1 : s + T + 1] for s in starts.tolist()])
    with torch.no_grad():
        model.eval()
        return F.cross_entropy(model(x).transpose(1, 2), y, reduction="none").mean(0)

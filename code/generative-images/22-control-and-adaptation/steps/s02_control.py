import copy

import torch
import torch.nn.functional as F
from lab.denoisers import AttnBlock, Context
from s01_layout import MAP_CHANNELS
from torch import nn


def join(cin, cout, zero):
    """A 1 x 1 convolution joining the copy to the frozen model; zero: weights start at 0."""
    conv = nn.Conv2d(cin, cout, 1)
    if zero:
        nn.init.zeros_(conv.weight)
        nn.init.zeros_(conv.bias)
    return conv


class ControlBranch(nn.Module):
    """A trainable copy of the U-Net's encoder half that reads a layout map, and the joins
    that turn its features into residuals for the frozen U-Net's skips and middle."""

    def __init__(self, unet, zero=True):
        super().__init__()
        torch.manual_seed(0)  # the random joins of the failure below
        for name in ("embed", "inp", "down", "down_attn", "downsample", "mid1", "mid_attn",
                     "mid2"):
            setattr(self, name, copy.deepcopy(getattr(unet, name)))
        self.hint = join(MAP_CHANNELS, unet.inp.out_channels, zero)
        widths = [b.conv2.out_channels for b in unet.down] + [unet.mid2.conv2.out_channels]
        self.joins = nn.ModuleList(join(c, c, zero) for c in widths)

    def forward(self, x, t, context, layout):
        e = self.embed(t)
        h = self.inp(x) + self.hint(layout)
        feats = []
        for k, (block, attn) in enumerate(zip(self.down, self.down_attn, strict=True)):
            h = block(h, e)
            h = attn(h, context) if isinstance(attn, AttnBlock) else attn(h)
            feats.append(h)
            if k < len(self.downsample):
                h = self.downsample[k](h)
        feats.append(self.mid2(self.mid_attn(self.mid1(h, e), context), e))
        return [j(f) for j, f in zip(self.joins, feats, strict=True)]


class Controlled(nn.Module):
    """Chapter 21's text-to-image model, frozen, steered by a ControlBranch. The layout of the
    batch is set on the model before a call; strength scales every residual."""

    def __init__(self, base, zero=True):
        super().__init__()
        self.branch = ControlBranch(base.unet, zero).requires_grad_(True)  # a trainable copy
        self.base = base.requires_grad_(False)
        self.layout, self.strength = None, 1.0

    def null_cond(self, n):
        return self.base.null_cond(n)

    def forward(self, x, t, cond):
        u = self.base.unet
        context = Context(self.base.text(cond.tokens[..., 0].long()), cond.mask)
        layout = self.layout.repeat(len(x) // len(self.layout), 1, 1, 1)  # guided: 2 halves
        extra = [self.strength * r for r in self.branch(x, t, context, layout)]
        e, h, skips = u.embed(t), u.inp(x), []
        for k in range(u.levels):
            h = u._attend(u.down_attn[k], u.down[k](h, e), context)
            skips.append(h + extra[k])
            h = u.downsample[k](h) if k < u.levels - 1 else h
        h = u.mid2(u._attend(u.mid_attn, u.mid1(h, e), context), e) + extra[-1]
        for k in range(u.levels):
            h = u.up[k](torch.cat([h, skips.pop()], dim=1), e)
            h = u._attend(u.up_attn[k], h, context)
            if k < u.levels - 1:
                h = u.upsample[k](F.interpolate(h, scale_factor=2, mode="nearest"))
        return u.out(F.silu(u.out_norm(h)))

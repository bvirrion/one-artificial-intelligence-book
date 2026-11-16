import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from lab.denoisers import time_embedding
from torch import nn

CH18 = Path(__file__).resolve().parents[2] / "18-project-from-points-to-small-images"
CH19 = CH18.parent / "19-latent-diffusion"
for chapter in (CH18, CH19):  # chapter 18's loop, schedule and pixel model; 19's scores
    sys.path.append(str(chapter / "steps"))


class Block(nn.Module):
    """Two 3x3 convolutions; the time vector is added to the features between them."""

    def __init__(self, cin, cout, emb):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1)
        self.norm1, self.norm2 = nn.GroupNorm(8, cout), nn.GroupNorm(8, cout)
        self.time = nn.Linear(emb, cout)

    def forward(self, x, e):
        h = F.silu(self.norm1(self.conv1(x))) + self.time(e)[:, :, None, None]
        return F.silu(self.norm2(self.conv2(h)))


class TinyUNet(nn.Module):
    """Two levels, 28 -> 14 -> 7 and back; each way up concatenates the features from the
    way down at the same size, unless skips=False. time="channel" gives the network the time
    only as a constant extra input channel, instead of a vector added in every block."""

    def __init__(self, base=16, skips=True, emb=64, time="vector"):
        super().__init__()
        self.skips, self.emb, self.by_channel = skips, emb, time == "channel"
        self.time = nn.Sequential(nn.Linear(emb, emb), nn.SiLU(), nn.Linear(emb, emb))
        c1, c2, c3 = base, 2 * base, 4 * base
        self.d1 = Block(2 if self.by_channel else 1, c1, emb)
        self.d2, self.mid = Block(c1, c2, emb), Block(c2, c3, emb)
        k = 2 if skips else 1  # a concatenated skip doubles the channels going in
        self.u2, self.u1 = Block(c3 // 2 * k, c2, emb), Block(c2 // 2 * k, c1, emb)
        self.up2, self.up1 = nn.Conv2d(c3, c3 // 2, 1), nn.Conv2d(c2, c2 // 2, 1)
        self.out = nn.Conv2d(c1, 1, 1)

    def forward(self, x, t, cond=None, show=False):
        e = self.time(time_embedding(t, self.emb))
        if self.by_channel:
            e, x = torch.zeros_like(e), torch.cat([x, t.view(-1, 1, 1, 1).expand_as(x)], 1)
        h1 = self.d1(x, e)                          # (B, 16, 28, 28)
        h2 = self.d2(F.avg_pool2d(h1, 2), e)        # (B, 32, 14, 14)
        h3 = self.mid(F.avg_pool2d(h2, 2), e)       # (B, 64, 7, 7)
        u = self.up2(F.interpolate(h3, scale_factor=2.0))
        u = self.u2(torch.cat([u, h2], 1) if self.skips else u, e)
        u = self.up1(F.interpolate(u, scale_factor=2.0))
        u = self.u1(torch.cat([u, h1], 1) if self.skips else u, e)
        if show:
            for name, h in (("down 1", h1), ("down 2", h2), ("bottom", h3), ("up 1", u)):
                print(f"{name:7}: {tuple(h.shape)}")
        return self.out(u)


if __name__ == "__main__":
    for skips in (True, False):
        model = TinyUNet(skips=skips)
        print(f"skips={skips}: {sum(p.numel() for p in model.parameters()):,} parameters")
        model(torch.zeros(2, 1, 28, 28), torch.full((2,), 0.5), show=skips)

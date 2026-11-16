import torch
from s01_sequence import digits
from s05_train import nll_bits, train
from s07_test import dependencies, raster_violations
from s08_blind_spot import unseen
from torch import nn
from torch.nn import functional as F


def gate(a):
    """Half the channels through tanh, times the other half through a sigmoid."""
    f, g = a.chunk(2, 1)
    return torch.tanh(f) * torch.sigmoid(g)


class GatedLayer(nn.Module):
    """A vertical stack (rows above) and a horizontal stack (left in this row)."""

    def __init__(self, cin, w, k, first, classes):
        super().__init__()
        self.k, self.first = k, first
        self.v = nn.Conv2d(cin, 2 * w, (k // 2 + 1, k))  # rows r - k//2 .. r
        self.h = nn.Conv2d(cin, 2 * w, (1, k // 2 + 1))  # columns c - k//2 .. c
        self.v_to_h, self.out = nn.Conv2d(2 * w, 2 * w, 1), nn.Conv2d(w, w, 1)
        self.cond = nn.Embedding(classes, 4 * w) if classes else None
        mask = torch.ones(1, k // 2 + 1)
        mask[0, -1] = 0 if first else 1  # mask A: the first layer may not see column c
        self.register_buffer("mask", mask)

    def forward(self, v, h, y=None):
        k = self.k
        vv = self.v(F.pad(v, (k // 2, k // 2, k // 2, 0)))
        down = F.pad(vv, (0, 0, 1, 0))[:, :, :-1]  # shift down: rows above only
        hh = F.conv2d(F.pad(h, (k // 2, 0, 0, 0)), self.h.weight * self.mask, self.h.bias)
        hh = hh + self.v_to_h(down)
        if self.cond is not None:
            cv, ch = self.cond(y)[:, :, None, None].chunk(2, 1)
            vv, hh = vv + cv, hh + ch
        hh = self.out(gate(hh))
        return gate(vv), hh if self.first else h + hh


class GatedPixelCNN(nn.Module):
    def __init__(self, width=24, layers=5, k=5, levels=17, classes=0, seed=0):
        torch.manual_seed(seed)
        super().__init__()
        self.levels = levels
        self.layers = nn.ModuleList(
            GatedLayer(1 if i == 0 else width, width, k, i == 0, classes)
            for i in range(layers))
        self.head = nn.Sequential(nn.ReLU(), nn.Conv2d(width, levels, 1))

    def forward(self, x, y=None):
        v = h = x.float() / (self.levels - 1)
        for layer in self.layers:
            v, h = layer(v, h, y)
        return self.head(h)


if __name__ == "__main__":
    deps = dependencies(GatedPixelCNN())
    print("raster violations:", len(raster_violations(deps)))
    blind = sum(len(unseen(deps, i)) for i in range(64))
    print("unseen earlier pixels over all 64 outputs:", blind)
    tr, _, te, _ = digits()
    model = train(GatedPixelCNN(), tr)
    with torch.no_grad():
        print(f"gated PixelCNN: train {nll_bits(model, tr):.3f},"
              f" test {nll_bits(model, te):.3f} bits per pixel")
    print("parameters:", sum(p.numel() for p in model.parameters()))

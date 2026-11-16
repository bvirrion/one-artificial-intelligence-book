import copy
import sys

import torch
from s01_layout import MAP_CHANNELS
from s04_control_train import SAVE, evaluate, trained_at
from s04_train import trained  # chapter 21
from torch import nn


class Naive(nn.Module):
    """Chapter 21's model with every weight trainable and the layout map as extra input
    channels, whose weights start at zero."""

    def __init__(self, base):
        super().__init__()
        self.model = copy.deepcopy(base).requires_grad_(True)
        old = self.model.unet.inp
        new = nn.Conv2d(3 + MAP_CHANNELS, old.out_channels, 3, padding=1)
        with torch.no_grad():
            new.weight.zero_()
            new.weight[:, :3] = old.weight
            new.bias.copy_(old.bias)
        self.model.unet.inp = new
        self.layout, self.strength = None, 1.0

    def null_cond(self, n):
        return self.model.null_cond(n)

    def forward(self, x, t, cond):
        layout = self.layout.repeat(len(x) // len(self.layout), 1, 1, 1)
        return self.model(torch.cat([x, layout], dim=1), t, cond)


def naive(step=SAVE[-1]):
    return trained_at("naive", lambda: Naive(trained()), step)


if __name__ == "__main__" and sys.argv[1:2] == ["--train"]:
    naive()
elif __name__ == "__main__":
    for step in SAVE:
        iou, passed, _ = evaluate(naive(step))
        print(f"everything trained, step {step:5}: map agreement {iou:.3f},"
              f" caption pass rate {passed:.3f}")

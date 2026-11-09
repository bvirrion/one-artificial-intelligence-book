import torch
from lab.nets import small_cnn
from torch import nn


def count(module):
    return sum(p.numel() for p in module.parameters())


def averaged(width=16):
    """small_cnn's convolutions, the mean of each of its 32 maps, one linear layer."""
    return nn.Sequential(*small_cnn(1, 10, width)[:6], nn.AdaptiveAvgPool2d(1), nn.Flatten(),
                         nn.Linear(2 * width, 10))


for name, model in (("flatten", small_cnn(1, 10)), ("mean of each map", averaged())):
    print(f"{name:17s} {count(model):6d} parameters, head {count(model[-1]):5d}", end="")
    for side in (28, 36, 64):
        try:
            model(torch.zeros(1, 1, side, side))
            print(f"   {side}x{side}: runs", end="")
        except RuntimeError:
            print(f"   {side}x{side}: fails", end="")
    print()

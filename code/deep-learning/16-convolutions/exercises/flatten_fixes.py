"""Exercise 5: three ways to stop the flatten crash of s07 when a block is added."""
import torch
from torch import nn


def trunk():
    torch.manual_seed(0)
    return [nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
            nn.Conv2d(32, 32, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2)]


x = torch.zeros(64, 1, 28, 28)
features = nn.Sequential(*trunk(), nn.Flatten())
size = features(torch.zeros(1, 1, 28, 28)).shape[1]
measured = nn.Sequential(features, nn.Linear(size, 10))
lazy = nn.Sequential(*trunk(), nn.Flatten(), nn.LazyLinear(10))
averaged = nn.Sequential(*trunk(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(32, 10))
for name, model in (("measure once", measured), ("LazyLinear", lazy), ("global average", averaged)):
    out = model(x)
    heads = [m for m in model.modules() if isinstance(m, nn.Linear)]  # a LazyLinear becomes one when first run
    head = sum(p.numel() for m in heads for p in m.parameters())
    print(f"{name:15s} output {tuple(out.shape)}   head parameters {head}")
for name, model in (("measure once", measured), ("LazyLinear", lazy), ("global average", averaged)):
    try:
        print(f"{name:15s} on 36 x 36: output {tuple(model(torch.zeros(1, 1, 36, 36)).shape)}")
    except RuntimeError as error:
        print(f"{name:15s} on 36 x 36: {str(error)[:60]}")

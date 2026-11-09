"""Piecewise-linear interpolation written as one ReLU layer: the construction in the universal approximation story."""
import math

import torch
from torch import nn


def from_knots(knots, values):
    """A one-hidden-layer ReLU network passing through these points, flat outside them."""
    slopes = (values[1:] - values[:-1]) / (knots[1:] - knots[:-1])
    changes = torch.cat([slopes[:1], slopes[1:] - slopes[:-1], -slopes[-1:]])
    net = nn.Sequential(nn.Linear(1, len(knots)), nn.ReLU(), nn.Linear(len(knots), 1))
    with torch.no_grad():
        net[0].weight.copy_(torch.ones(len(knots), 1, dtype=net[0].weight.dtype))
        net[0].bias.copy_(-knots.float())
        net[2].weight.copy_(changes.float().unsqueeze(0))
        net[2].bias.fill_(values[0].item())
    return net


x = torch.linspace(-math.pi, math.pi, 4001).unsqueeze(1)
print("units  largest error  h^2 / 8")
for n in (3, 5, 9, 17, 33, 65):
    knots = torch.linspace(-math.pi, math.pi, n, dtype=torch.float64)
    net = from_knots(knots, torch.sin(knots))
    with torch.no_grad():
        err = (net(x) - torch.sin(x)).abs().max().item()
    h = 2 * math.pi / (n - 1)
    print(f"{n:5d}  {err:13.4f}  {h * h / 8:7.4f}")

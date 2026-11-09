"""Exercise 7: the effective receptive field of n stacked 3x3 convolutions, random weights, no nonlinearity.

The theoretical field is 2n + 1 pixels wide; the spread of the gradient grows like the square root of n."""
import math

import torch
from torch import nn

for n in (2, 4, 8, 16, 32):
    torch.manual_seed(0)
    stack = nn.Sequential(*(nn.Conv2d(4, 4, 3, padding=1, bias=False) for _ in range(n)))
    side = 2 * n + 41
    x = torch.randn(32, 4, side, side, requires_grad=True)
    stack(x)[:, :, side // 2, side // 2].sum().backward()
    weight = x.grad.pow(2).sum(dim=(0, 1, 2))  # gradient energy per column
    columns = torch.arange(side, dtype=torch.float32) - side // 2
    spread = math.sqrt((weight * columns**2).sum() / weight.sum())
    print(f"n {n:2d}  theoretical field {2 * n + 1:3d}  spread of the gradient {spread:5.2f}"
          f"  spread / sqrt(n) {spread / math.sqrt(n):.2f}  share of the field {2 * spread / (2 * n + 1):.2f}")

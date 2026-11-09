"""Multiply the loss by 1000: how far does each optimiser's first step go?"""
import torch
from torch import nn
from torch.nn import functional as F

torch.manual_seed(0)
x, y = torch.randn(64, 10), torch.randint(0, 3, (64,))
for name in ("SGD", "Adam"):
    for scale in (1.0, 1000.0):
        torch.manual_seed(1)
        model = nn.Linear(10, 3)
        start = model.weight.detach().clone()
        opt = getattr(torch.optim, name)(model.parameters(), lr=0.01)
        (scale * F.cross_entropy(model(x), y)).backward()
        opt.step()
        print(f"{name:4s} loss x {scale:6.0f}: largest weight change {(model.weight - start).abs().max().item():.6f}")

import math

import torch
from lab.nets import mlp
from torch import nn

x = torch.linspace(-math.pi, math.pi, 400).unsqueeze(1)
y = torch.sin(x)
print("width  largest error  mean squared error")
for width in (1, 2, 4, 8, 16, 32, 64):
    best = (float("inf"), float("inf"))
    for seed in range(3):
        torch.manual_seed(seed)
        model = mlp((1, width, 1))
        opt = torch.optim.Adam(model.parameters(), lr=0.01)
        for _ in range(3000):
            loss = nn.functional.mse_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        err = (model(x) - y).abs().max().item()
        best = min(best, (err, loss.item()))
    print(f"{width:5d}  {best[0]:13.4f}  {best[1]:18.6f}")

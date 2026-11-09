"""A polynomial activation: one hidden layer of x^2, however wide, makes a quadratic."""
import math

import numpy as np
import torch
from torch import nn


class Square(nn.Module):
    def forward(self, x):
        return x * x


x = torch.linspace(-math.pi, math.pi, 400, dtype=torch.float64).unsqueeze(1)
y = torch.sin(x)
coefficients = np.polyfit(x.flatten().numpy(), y.flatten().numpy(), 2)
best = ((np.polyval(coefficients, x.flatten().numpy()) - y.flatten().numpy()) ** 2).mean()
print(f"best quadratic: mean squared error {best:.4f}")
for width in (2, 8, 64, 256):
    torch.manual_seed(0)
    model = nn.Sequential(nn.Linear(1, width), Square(), nn.Linear(width, 1)).double()
    opt = torch.optim.Adam(model.parameters(), lr=0.01)
    for _ in range(3000):
        loss = nn.functional.mse_loss(model(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"width {width:3d}: mean squared error {loss.item():.4f}")

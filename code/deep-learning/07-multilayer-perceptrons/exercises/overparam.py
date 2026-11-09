"""The 16-piece sawtooth from random weights: does a wider network of the same depth find it?"""
import torch
from torch import nn


def target(x, k):
    for _ in range(k):
        x = 2 * torch.relu(x) - 4 * torch.relu(x - 0.5) + 2 * torch.relu(x - 1)
    return x


x = torch.linspace(0, 1, 1024).unsqueeze(1)
y = target(x, 4)
for width in (3, 16, 64):
    errors = []
    for seed in range(3):
        torch.manual_seed(seed)
        layers = []
        for _ in range(4):
            layers += [nn.Linear(1, width), nn.ReLU(), nn.Linear(width, 1)]
        model = nn.Sequential(*layers)
        opt = torch.optim.Adam(model.parameters(), lr=0.005)
        for _ in range(5000):
            loss = nn.functional.mse_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        errors.append(round(loss.item(), 4))
    print(f"width {width:2d}: {sum(p.numel() for p in model.parameters()):5d} parameters, mean squared error {errors}")

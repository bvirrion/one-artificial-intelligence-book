import torch
from torch import nn


def target(x, k):
    for _ in range(k):
        x = 2 * torch.relu(x) - 4 * torch.relu(x - 0.5) + 2 * torch.relu(x - 1)
    return x


x = torch.linspace(0, 1, 1024).unsqueeze(1)
for k in (2, 3, 4, 6):
    y = target(x, k)
    errors = []
    for seed in range(3):
        torch.manual_seed(seed)
        layers = []
        for _ in range(k):
            layers += [nn.Linear(1, 3), nn.ReLU(), nn.Linear(3, 1)]
        model = nn.Sequential(*layers)
        opt = torch.optim.Adam(model.parameters(), lr=0.005)
        for _ in range(5000):
            loss = nn.functional.mse_loss(model(x), y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        errors.append(round(loss.item(), 4))
    n = sum(p.numel() for p in model.parameters())
    print(f"{2**k:3d} pieces: the sawtooth's own shape, {n:2d} parameters, trained from random weights: {errors}")

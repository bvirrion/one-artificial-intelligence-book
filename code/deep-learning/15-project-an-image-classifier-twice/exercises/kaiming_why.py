"""Kaiming against PyTorch's default init, both in PyTorch: the first layer's scale, and 8 seeds of training."""
import numpy as np
import torch
from torch import nn
from twin_steps import load

run = load("s08_float64")
x = torch.from_numpy(run["x64"][:1000])
for name in ("default", "kaiming"):
    torch.manual_seed(0)
    first = nn.Linear(784, 256).double()
    if name == "kaiming":
        nn.init.kaiming_normal_(first.weight, nonlinearity="relu")
        nn.init.zeros_(first.bias)
    h = torch.relu(first(x))
    print(f"{name:8s} weight std {first.weight.std():.4f}   mean squared hidden output {h.pow(2).mean():.4f}")


def last_epoch(seed, kaiming):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(784, 256), nn.ReLU(), nn.Linear(256, 10)).double()
    if kaiming:
        nn.init.kaiming_normal_(model[0].weight, nonlinearity="relu")
        nn.init.zeros_(model[0].bias)
    opt, losses = torch.optim.Adam(model.parameters(), lr=1e-3), []
    for batch in map(torch.from_numpy, run["plan"](seed)):
        loss = nn.functional.cross_entropy(model(torch.from_numpy(run["x64"])[batch]), run["y32"][batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return np.mean(losses[-156:])


gaps = np.array([last_epoch(s, True) - last_epoch(s, False) for s in range(8)])
print(f"kaiming minus default, last epoch's loss, 8 seeds: {gaps.mean():+.4f} +- {gaps.std(ddof=1):.4f}")

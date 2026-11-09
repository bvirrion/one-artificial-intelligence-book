"""The data and three fitted lines."""
import csv
from pathlib import Path

import torch
from torch.nn import functional as F

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/08-loss-functions"
rng = torch.Generator().manual_seed(0)
x = torch.linspace(0, 1, 100).unsqueeze(1)
y = 2 * x + 1 + 0.05 * torch.randn(100, 1, generator=rng)
y[torch.randperm(100, generator=rng)[:10]] += 8.0
LOSSES = {"squared": F.mse_loss, "absolute": F.l1_loss, "huber": lambda a, b: F.huber_loss(a, b, delta=0.5)}
fits = {}
for name, loss_fn in LOSSES.items():
    w, b = torch.zeros(1, requires_grad=True), torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([w, b], lr=0.05)
    for _ in range(20000):
        loss = loss_fn(x * w + b, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    fits[name] = (x * w + b).detach().flatten().tolist()
with (OUT / "outliers.csv").open("w", newline="") as f:
    out = csv.writer(f)
    out.writerow(["x", "y", *fits])
    for i, (a, c) in enumerate(zip(x.flatten().tolist(), y.flatten().tolist(), strict=True)):
        out.writerow([f"{a:.4f}", f"{c:.4f}", *[f"{fits[k][i]:.4f}" for k in fits]])

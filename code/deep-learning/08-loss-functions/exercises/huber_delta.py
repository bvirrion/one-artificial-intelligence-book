"""Huber's delta, between squared error and absolute error."""
import torch
from torch.nn import functional as F

rng = torch.Generator().manual_seed(0)
x = torch.linspace(0, 1, 100).unsqueeze(1)
y = 2 * x + 1 + 0.05 * torch.randn(100, 1, generator=rng)
y[torch.randperm(100, generator=rng)[:10]] += 8.0
for delta in (0.01, 0.1, 0.5, 2.0, 10.0):
    w, b = torch.zeros(1, requires_grad=True), torch.zeros(1, requires_grad=True)
    opt = torch.optim.SGD([w, b], lr=0.5 if delta < 0.5 else 0.05)
    for _ in range(20000):
        loss = F.huber_loss(x * w + b, y, delta=delta)
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"delta {delta:5.2f}  slope {w.item():6.3f}  intercept {b.item():6.3f}")

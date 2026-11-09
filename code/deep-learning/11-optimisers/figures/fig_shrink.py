"""First-layer weights on the digits, cut into ten groups by gradient size: |w| with decay / |w| without."""
import csv
from pathlib import Path

import torch
from lab.images import load_digits
from lab.nets import mlp
from torch.nn import functional as F

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/11-optimisers"
train_x, train_y, _, _ = load_digits()
x = train_x.flatten(1)


def train(make, steps=500):
    torch.manual_seed(0)
    model = mlp((64, 64, 10))
    opt = make(model.parameters())
    squares = torch.zeros_like(model[0].weight)
    for _ in range(steps):
        loss = F.cross_entropy(model(x), train_y)
        opt.zero_grad()
        loss.backward()
        squares += model[0].weight.grad**2
        opt.step()
    return model[0].weight.detach().flatten(), (squares / steps).sqrt().flatten()


plain, size = train(lambda p: torch.optim.Adam(p, lr=0.001))
l2, _ = train(lambda p: torch.optim.Adam(p, lr=0.001, weight_decay=0.1))
adamw, _ = train(lambda p: torch.optim.AdamW(p, lr=0.001, weight_decay=0.1))
order = size.argsort()
with open(OUT / "shrink.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["gradient", "l2", "adamw"])
    for part in order.chunk(10):
        base = plain[part].abs().sum()
        w.writerow([f"{size[part].mean().item():.6f}", f"{(l2[part].abs().sum() / base).item():.4f}",
                    f"{(adamw[part].abs().sum() / base).item():.4f}"])

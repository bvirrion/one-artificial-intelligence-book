"""Test cross-entropy while recovering from a confident wrong start, for the two losses."""
import csv
from pathlib import Path

import torch
from lab.images import load_digits
from lab.nets import mlp
from torch.nn import functional as F

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/08-loss-functions"
train_x, train_y, test_x, test_y = load_digits()
x, tx = train_x.flatten(1), test_x.flatten(1)
LOSSES = {"ce": lambda z, y: F.cross_entropy(z, y),
          "se": lambda z, y: F.mse_loss(F.softmax(z, dim=1), F.one_hot(y, 10).float())}
rows = {}
for loss_fn in LOSSES.values():
    torch.manual_seed(0)
    model = mlp((64, 32, 10))
    with torch.no_grad():
        model[-1].bias[9] += 12.0
    opt = torch.optim.SGD(model.parameters(), lr=0.5)
    for step in range(1001):
        if step % 5 == 0:
            with torch.no_grad():
                rows.setdefault(step, []).append((model(tx).argmax(1) == test_y).float().mean().item())
        loss = loss_fn(model(x), train_y)
        opt.zero_grad()
        loss.backward()
        opt.step()
with (OUT / "recovery.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "ce", "se"])
    for step, row in rows.items():
        w.writerow([step, *[f"{v:.4f}" for v in row]])

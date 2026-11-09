"""Held-out loss and accuracy on one training run: the loss turns, the accuracy does not."""
import csv
from pathlib import Path

import torch
from lab.images import load_digits
from lab.nets import mlp
from torch.nn import functional as F

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/08-loss-functions"
train_x, train_y, test_x, test_y = load_digits(train=300)
x, tx = train_x.flatten(1), test_x.flatten(1)
torch.manual_seed(0)
model = mlp((64, 128, 10))
opt = torch.optim.SGD(model.parameters(), lr=0.5)
rows = []
for step in range(6001):
    if step % 50 == 0:
        with torch.no_grad():
            z = model(tx)
            accuracy = (z.argmax(1) == test_y).float().mean().item()
            rows.append([step, f"{F.cross_entropy(z, test_y).item():.4f}", f"{accuracy:.4f}"])
    loss = F.cross_entropy(model(x), train_y)
    opt.zero_grad()
    loss.backward()
    opt.step()
with (OUT / "overconfident.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "loss", "accuracy"])
    w.writerows(rows)

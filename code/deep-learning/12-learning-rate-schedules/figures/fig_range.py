"""The LR range test of s02, every step: learning rate and smoothed loss."""
import csv
import math
from pathlib import Path

import torch
from lab.images import load_fashion
from lab.nets import mlp
from torch.nn import functional as F

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/12-learning-rate-schedules"
train_x, train_y, _, _ = load_fashion()
x, y = train_x[:10000].flatten(1), train_y[:10000]
low, high = 1e-5, 10.0
torch.manual_seed(0)
model = mlp((784, 128, 10))
opt = torch.optim.SGD(model.parameters(), lr=0.0, momentum=0.9)
rows, smooth = [], None
for step, batch in enumerate(torch.randperm(10000).split(64)):
    lr = low * (high / low) ** (step / 156)
    for group in opt.param_groups:
        group["lr"] = lr
    loss = F.cross_entropy(model(x[batch]), y[batch])
    opt.zero_grad()
    loss.backward()
    opt.step()
    smooth = loss.item() if smooth is None else 0.8 * smooth + 0.2 * loss.item()
    rows.append((lr, smooth))
    if not math.isfinite(smooth) or smooth > 4 * min(s for _, s in rows):
        break
with open(OUT / "range.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["lr", "loss"])
    for lr, smooth in rows:
        w.writerow([f"{lr:.6g}", f"{smooth:.4f}"])

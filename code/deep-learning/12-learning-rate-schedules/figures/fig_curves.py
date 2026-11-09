"""Test accuracy after each epoch for constant 0.03, step decay from 0.1 and cosine from 0.1, seed 0, as in s06."""
import csv
import math
from pathlib import Path

import torch
from lab.images import load_fashion
from lab.nets import mlp
from torch.nn import functional as F

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/12-learning-rate-schedules"
train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:10000].flatten(1), train_y[:10000], test_x.flatten(1)
SCHEDULES = {
    "constant": lambda step: 0.03,
    "step_decay": lambda step: 0.1 * 0.3 ** (step // (3 * 157)),
    "cosine": lambda step: 0.05 * (1 + math.cos(math.pi * step / 1570)),
}
curves = {}
for name, lr_at in SCHEDULES.items():
    torch.manual_seed(0)
    model = mlp((784, 128, 10))
    opt = torch.optim.SGD(model.parameters(), lr=0.0, momentum=0.9)
    step, scores = 0, []
    for _ in range(10):
        for batch in torch.randperm(10000).split(64):
            for group in opt.param_groups:
                group["lr"] = lr_at(step)
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
            step += 1
        with torch.no_grad():
            scores.append((model(tx).argmax(1) == test_y).float().mean().item())
    curves[name] = scores
with open(OUT / "curves.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["epoch", *curves])
    for epoch in range(10):
        w.writerow([epoch + 1, *(f"{curves[name][epoch]:.4f}" for name in curves)])

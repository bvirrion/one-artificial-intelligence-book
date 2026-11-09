"""Test accuracy by epoch at depth 30 and 50, Xavier against Kaiming on ReLU, mean of three seeds."""
import csv
from pathlib import Path

import torch
from lab.images import load_fashion
from lab.nets import init_kaiming, init_xavier, mlp
from torch.nn import functional as F

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/09-initialisation"
train_x, train_y, test_x, test_y = load_fashion()
x, y, tx = train_x[:5000].flatten(1), train_y[:5000], test_x.flatten(1)


def curve(depth, init, seed):
    torch.manual_seed(seed)
    model = init(mlp((784, *[64] * depth, 10)))
    opt = torch.optim.SGD(model.parameters(), lr=0.02)
    out = []
    for _ in range(10):
        order = torch.randperm(5000)
        for i in range(0, 5000, 64):
            batch = order[i : i + 64]
            loss = F.cross_entropy(model(x[batch]), y[batch])
            opt.zero_grad()
            loss.backward()
            opt.step()
        out.append((model(tx).argmax(1) == test_y).float().mean().item())
    return out


rows = {}
for depth in (30, 50):
    for name, init in (("xavier", init_xavier), ("kaiming", init_kaiming)):
        runs = [curve(depth, init, seed) for seed in range(3)]
        rows[f"{name}{depth}"] = [sum(c) / 3 for c in zip(*runs, strict=True)]
with open(OUT / "depth.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["epoch", *rows])
    for epoch in range(10):
        w.writerow([epoch + 1, *(f"{rows[k][epoch]:.4f}" for k in rows)])

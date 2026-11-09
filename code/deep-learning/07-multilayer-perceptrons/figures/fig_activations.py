"""Four activations and their slopes."""
import csv
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/07-multilayer-perceptrons"
x = torch.linspace(-4, 4, 161, requires_grad=True, dtype=torch.float64)
FUNCTIONS = {"sigmoid": torch.sigmoid, "tanh": torch.tanh, "relu": torch.relu, "gelu": torch.nn.functional.gelu}
columns = {"x": x.detach()}
for name, f in FUNCTIONS.items():
    y = f(x)
    columns[name] = y.detach()
    columns["d" + name] = torch.autograd.grad(y.sum(), x)[0]
with (OUT / "activations.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(columns)
    for row in zip(*[c.tolist() for c in columns.values()], strict=True):
        w.writerow([f"{v:.5f}" for v in row])

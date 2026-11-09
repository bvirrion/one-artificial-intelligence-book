"""The linear regions of one small random ReLU network, by activation pattern."""
import csv
from pathlib import Path

import numpy as np
import torch
from lab.nets import mlp

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/07-multilayer-perceptrons"
torch.manual_seed(1)
model = mlp((2, 8, 8, 2))
axis = torch.linspace(-3, 3, 70)
grid = torch.stack([axis.repeat_interleave(70), axis.repeat(70)], dim=1)[:, [1, 0]]
states, x = [], grid
with torch.no_grad():
    for layer in model:
        x = layer(x)
        if isinstance(layer, torch.nn.ReLU):
            states.append(x > 0)
bits = torch.cat(states, dim=1).long()
_, ids = torch.unique(bits, dim=0, return_inverse=True)
shuffle = np.random.default_rng(0).permutation(int(ids.max()) + 1)
with (OUT / "regions.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["x", "y", "id"])
    for (a, b), c in zip(grid.tolist(), ids.tolist(), strict=True):
        w.writerow([f"{a:.3f}", f"{b:.3f}", int(shuffle[c])])

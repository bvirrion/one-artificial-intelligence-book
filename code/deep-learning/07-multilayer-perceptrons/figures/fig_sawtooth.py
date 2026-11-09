"""The composed triangle at depth 1 to 4."""
import csv
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/07-multilayer-perceptrons"
x = torch.linspace(0, 1, 513, dtype=torch.float64)
rows, y = {"x": x}, x
for k in range(1, 5):
    y = 2 * torch.relu(y) - 4 * torch.relu(y - 0.5) + 2 * torch.relu(y - 1)
    rows[f"k{k}"] = y
with (OUT / "sawtooth.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(rows)
    for row in zip(*[c.tolist() for c in rows.values()], strict=True):
        w.writerow([f"{v:.5f}" for v in row])

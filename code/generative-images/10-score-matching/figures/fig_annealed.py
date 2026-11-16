"""Annealed Langevin on the ring: 600 of s10's chains after levels 1, 4, 7 and 10."""
import csv
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_true_score import RING  # noqa: E402
from s07_one_level import langevin  # noqa: E402
from s09_levels import SIGMAS, train_ncsn  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
model, g = train_ncsn(RING), torch.Generator().manual_seed(5)
x = 6 * torch.rand(600, 2, generator=g) - 3
rows = []
with torch.no_grad():
    for i, sigma in enumerate(SIGMAS.tolist()):
        x = langevin(lambda y, s=sigma: model(y, s), x, 0.02 * sigma ** 2, 100, g)
        if i in (0, 3, 6, 9):
            rows += [[i + 1, f"{a:.4f}", f"{b:.4f}"] for a, b in x.tolist()]
with open(OUT / "annealed.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["level", "x", "y"])
    w.writerows(rows)
print("levels 1, 4, 7, 10: sigma", ", ".join(f"{SIGMAS[i]:.2f}" for i in (0, 3, 6, 9)))

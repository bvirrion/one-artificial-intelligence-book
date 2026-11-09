"""Steps to reach |p| < 1e-6 on a bowl of condition number kappa: best plain step against best momentum."""
import csv
import math
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/11-optimisers"


def steps_to_tolerance(kappa, momentum, tol=1e-6, limit=200_000):
    curvature = torch.tensor([1.0, kappa], dtype=torch.float64)
    if momentum:
        lr = 4 / (1 + math.sqrt(kappa)) ** 2
        beta = ((math.sqrt(kappa) - 1) / (math.sqrt(kappa) + 1)) ** 2
    else:
        lr, beta = 2 / (1 + kappa), 0.0
    p = torch.tensor([1.0, 1.0], dtype=torch.float64)
    velocity = torch.zeros(2, dtype=torch.float64)
    for step in range(1, limit):
        velocity = beta * velocity - lr * curvature * p
        p = p + velocity
        if p.norm() < tol:
            return step
    return limit


with open(OUT / "kappa.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["kappa", "plain", "momentum"])
    for kappa in (3, 10, 30, 100, 300, 1000, 3000, 10000):
        w.writerow([kappa, steps_to_tolerance(kappa, False), steps_to_tolerance(kappa, True)])

"""Paths of plain gradient descent, momentum and Adam on the bowl x^2/2 + 10 y^2/2, and the bowl's contours."""
import csv
import math
from pathlib import Path

import torch

OUT = Path(__file__).resolve().parents[4] / "figdata/deep-learning/11-optimisers"
CURVATURE = torch.tensor([1.0, 10.0], dtype=torch.float64)
START = (-9.0, 2.0)


def path(rule, steps=30):
    p = torch.tensor(START, dtype=torch.float64)
    velocity, m, v, points = torch.zeros(2, dtype=torch.float64), 0.0, 0.0, [p.clone()]
    for t in range(1, steps + 1):
        g = CURVATURE * p
        if rule == "plain":
            p = p - 0.18 * g
        elif rule == "momentum":
            velocity = 0.27 * velocity - 0.18 * g
            p = p + velocity
        else:
            m = 0.9 * m + 0.1 * g
            v = 0.999 * v + 0.001 * g**2
            p = p - 0.5 * (m / (1 - 0.9**t)) / ((v / (1 - 0.999**t)).sqrt() + 1e-8)
        points.append(p.clone())
    return points


with open(OUT / "paths.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["step", "plain_x", "plain_y", "momentum_x", "momentum_y", "adam_x", "adam_y"])
    runs = [path(rule) for rule in ("plain", "momentum", "adam")]
    for t in range(len(runs[0])):
        w.writerow([t, *(f"{run[t][k].item():.4f}" for run in runs for k in (0, 1))])
LEVELS = (1, 5, 15, 35, 61)
with open(OUT / "contours.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow([f"{axis}{level}" for level in LEVELS for axis in ("x", "y")])
    for k in range(73):
        angle = 2 * math.pi * k / 72
        row = []
        for level in LEVELS:
            r = math.sqrt(2 * level)
            row += [f"{r * math.cos(angle):.4f}", f"{r / math.sqrt(10) * math.sin(angle):.4f}"]
        w.writerow(row)

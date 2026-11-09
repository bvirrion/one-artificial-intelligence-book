"""Per-parameter gradient difference from PyTorch: the framework as written, and three mutants."""
import csv
import importlib.util
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

HERE = Path(__file__).resolve()
spec = importlib.util.spec_from_file_location("mutants", HERE.parents[1] / "steps/s15_mutants.py")
mu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mu)
OUT = HERE.parents[4] / "figdata/deep-learning/06-project-your-own-micro-framework"
FLOOR = 1e-20


def gaps(m):
    ours, theirs = mu.twin(m, (8, 6, 3))
    x, y = mu.point(0)
    m.cross_entropy(ours(m.Tensor(x)), y).backward()
    F.cross_entropy(theirs(torch.tensor(x)), torch.tensor(y)).backward()
    mine = dict(ours.named_parameters())
    return [max(float(np.abs(mine[k].grad - p.grad.numpy()).max()), FLOOR) for k, p in theirs.named_parameters()]


columns = {
    "right": mu.build(),
    "sign": mu.build(*mu.MUTANTS["sign of the matmul vjp"]),
    "unbroadcast": mu.build(*mu.MUTANTS["unbroadcast averages"]),
    "relu": mu.build(*mu.MUTANTS["relu passes at zero"]),
}
rows = {k: gaps(m) for k, m in columns.items()}
with (OUT / "gradient_gap.csv").open("w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["i", "name", *rows])
    for i, name in enumerate(("0.weight", "0.bias", "2.weight", "2.bias")):
        w.writerow([i, name, *[f"{rows[k][i]:.3e}" for k in rows]])

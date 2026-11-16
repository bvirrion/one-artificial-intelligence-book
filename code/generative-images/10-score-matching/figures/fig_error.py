"""Left: median relative score error against distance to the nearest centre, in 12 bins, for
the network trained at sigma 0.05 alone and the noise-conditional network at its smallest level
(both against the exact score of the ring blurred by 0.05). Right: the left mode's share on
two_modes, from s08 and s10's runs."""
import csv
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_true_score import RING, nearest  # noqa: E402
from s02_explicit import train  # noqa: E402
from s05_dsm import dsm  # noqa: E402
from s09_levels import train_ncsn  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
alone, model = train(dsm(0.05), steps=4000, n=1024), train_ncsn(RING)
x = 6 * torch.rand(20000, 2, generator=torch.Generator().manual_seed(1)) - 3
d, true = nearest(x), RING.convolved(0.05).score(x)
with torch.no_grad():
    errs = [(s - true).norm(dim=1) / true.norm(dim=1) for s in (alone(x), model(x, 0.05))]
edges = torch.linspace(0, 2.4, 13)
with open(OUT / "error.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["d", "alone", "ncsn", "count"])
    for a, b in zip(edges[:-1].tolist(), edges[1:].tolist(), strict=True):
        m = (d >= a) & (d < b)
        w.writerow([f"{(a + b) / 2:.2f}"] + [f"{e[m].median():.4f}" for e in errs] + [int(m.sum())])
print("error by distance: one level (0.05) and noise-conditional at 0.05")

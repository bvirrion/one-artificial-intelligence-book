"""Histograms of the distance to the nearest training point: test points, and the samples of
the tiny and the good bandwidth. Log-spaced bins; each column is a share of its 2,000 points."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from lab.genmetrics import nearest_distance  # noqa: E402
from s01_points import points  # noqa: E402
from s05_sample_kde import sample_kde  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name

train, test = points()
sets = {"test": test}
for name, h in (("tiny", 0.003), ("good", 0.05)):
    sets[name] = sample_kde(train, h, 2000, torch.Generator().manual_seed(2))
edges = torch.logspace(-4, -0.5, 29, dtype=torch.float64)
lines = ["left,right,centre," + ",".join(sets)]
shares = {}
for name, x in sets.items():
    d = nearest_distance(x, train)[0].clamp(edges[0], edges[-1] * 0.999)
    shares[name] = torch.histogram(d, bins=edges).hist / len(x)
for i in range(len(edges) - 1):
    a, b = edges[i].item(), edges[i + 1].item()
    vals = ",".join(f"{shares[n][i].item():.4f}" for n in sets)
    lines.append(f"{a:.6f},{b:.6f},{(a * b) ** 0.5:.6f},{vals}")
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "copies.csv").write_text("\n".join(lines) + "\n", encoding="utf8")

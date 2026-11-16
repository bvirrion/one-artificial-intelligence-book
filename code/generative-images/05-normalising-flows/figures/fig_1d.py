"""Histograms of a pushed Gaussian and the change-of-variables curve, for tanh and x^3 + x."""
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s01_1d import MAPS, pushed_density  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
x = torch.randn(1_000_000, generator=torch.Generator().manual_seed(0), dtype=torch.float64)
for file, (f, inverse, derivative, edge) in zip(("tanh", "cubic"), MAPS.values(), strict=True):
    edges = torch.linspace(-edge, edge, 41, dtype=torch.float64)
    hist = torch.histogram(f(x), bins=edges).hist / (len(x) * (edges[1] - edges[0]))
    rows = ["left,histogram"] + [f"{a:.5f},{h:.5f}" for a, h in zip(edges[:-1].tolist(), hist.tolist(),
                                                                  strict=True)]
    rows.append(f"{edges[-1]:.5f},{hist[-1]:.5f}")  # ybar interval needs the last right edge
    (OUT / f"oned_{file}.csv").write_text("\n".join(rows) + "\n", encoding="utf8")
    y = torch.linspace(-edge, edge, 401, dtype=torch.float64)
    curve = pushed_density(y, inverse, derivative)
    rows = ["y,formula"] + [f"{a:.5f},{c:.5f}" for a, c in zip(y.tolist(), curve.tolist(), strict=True)]
    (OUT / f"oned_{file}_curve.csv").write_text("\n".join(rows) + "\n", encoding="utf8")

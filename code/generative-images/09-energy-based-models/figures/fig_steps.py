"""Langevin samples of the ring: unadjusted at steps 0.005 and 0.015, adjusted (MALA) at 0.015;
600 points each, from s04 and s05's runs (same seed and start)."""
import csv
import sys
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
from s03_langevin import RING, langevin  # noqa: E402
from s05_mh import mala  # noqa: E402

OUT = HERE.parents[2] / "figdata/generative-images" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
g = torch.Generator().manual_seed(0)
start = torch.randn(4000, 2, generator=g)
panels = [langevin(RING.score, start, 0.005, 1000, g), langevin(RING.score, start, 0.015, 1000, g),
          mala(RING.log_density, RING.score, start, 0.015, 1000, g)[0]]
with open(OUT / "steps.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["panel", "x", "y"])
    for p, x in enumerate(panels):
        w.writerows([p, f"{a:.4f}", f"{b:.4f}"] for a, b in x[:600].tolist())
print("panels: unadjusted 0.005, unadjusted 0.015, MALA 0.015")

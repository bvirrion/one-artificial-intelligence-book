"""Fits at degree 1, 3, 9 on the ten points of the opening, with the sine they came from."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s06_validation import sample  # noqa: E402

OUT = ROOT / "figdata/classical-ml/05-what-learning-is"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
x, y = sample(10, rng)
with open(OUT / "points.csv", "w") as f:
    f.write("x,y\n")
    for a, b in zip(x, y, strict=True):
        f.write(f"{a:.4f},{b:.4f}\n")
grid = np.linspace(0, 1, 241)
fits = {d: np.polyval(np.polyfit(x, y, d), grid) for d in (1, 3, 9)}
with open(OUT / "fits.csv", "w") as f:
    f.write("x,truth,d1,d3,d9\n")
    for i, g in enumerate(grid):
        d9 = "nan" if abs(fits[9][i]) > 2.5 else f"{fits[9][i]:.4f}"
        f.write(f"{g:.4f},{np.sin(2 * np.pi * g):.4f},{fits[1][i]:.4f},{fits[3][i]:.4f},{d9}\n")

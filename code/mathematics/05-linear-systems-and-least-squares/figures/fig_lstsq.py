"""Chart data: the fifty points, the fit, the vertical residuals, and the fit through the origin."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(0)
x = rng.uniform(0, 10, size=50)
y = 2.0 + 0.7 * x + rng.normal(size=50)
X = np.column_stack([np.ones(50), x])
w = np.linalg.solve(X.T @ X, X.T @ y)
fit = X @ w
slope = (x @ y) / (x @ x)
with open(OUT / "points.csv", "w", encoding="utf8") as f:
    f.write("x,y,fit\n")
    for a, b, c in zip(x, y, fit, strict=True):
        f.write(f"{a:.4f},{b:.4f},{c:.4f}\n")
with open(OUT / "segments.csv", "w", encoding="utf8") as f:
    f.write("x,y\n")
    for a, b, c in zip(x, y, fit, strict=True):
        f.write(f"{a:.4f},{b:.4f}\n{a:.4f},{c:.4f}\nnan,nan\n")
with open(OUT / "lines.csv", "w", encoding="utf8") as f:
    f.write("x,with,without\n")
    for a in (0.0, 10.0):
        f.write(f"{a:.1f},{w[0] + w[1] * a:.4f},{slope * a:.4f}\n")

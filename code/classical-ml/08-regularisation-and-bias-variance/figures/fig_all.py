"""Paths of ridge and lasso, the decomposition, the two balls, and curves from twenty datasets."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_explode import powers, predict, sample  # noqa: E402
from s02_ridge import ridge  # noqa: E402
from s06_coordinate import lasso  # noqa: E402
from s10_decompose import NOISE, decompose  # noqa: E402

OUT = ROOT / "figdata/classical-ml/08-regularisation-and-bias-variance"
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(0)
x, y = sample(40, rng)
X = powers(x, 6)
X = X / X.std(axis=0)
with open(OUT / "ridge_path.csv", "w") as f:
    f.write("strength," + ",".join(f"w{i}" for i in range(6)) + "\n")
    for s in np.logspace(-3, 3, 37):
        f.write(f"{s:.5g}," + ",".join(f"{v:.4f}" for v in ridge(X, y, s)[0]) + "\n")
with open(OUT / "lasso_path.csv", "w") as f:
    f.write("strength," + ",".join(f"w{i}" for i in range(6)) + "\n")
    for s in np.logspace(-3, 0.3, 28):
        f.write(f"{s:.5g}," + ",".join(f"{v:.4f}" for v in lasso(X, y, s, sweeps=3000, tol=1e-7)[0]) + "\n")
with open(OUT / "decomposition.csv", "w") as f:
    f.write("strength,bias2,variance,noise,total,measured\n")
    for s in np.logspace(-1.5, 2.5, 17):
        b2, v, e = decompose(s, datasets=2000)
        f.write(f"{s:.5g},{b2:.4f},{v:.4f},{NOISE:.4f},{b2 + v + NOISE:.4f},{e:.4f}\n")
# Circular contours of the loss around the least-squares point, with the two balls that just touch one of them.
centre = np.array([1.3, 0.3])
r1 = 0.95  # soft thresholding at 0.35 gives (0.95, 0): a corner
p1 = np.array([0.95, 0.0])
radius = np.linalg.norm(p1 - centre)
r2 = np.linalg.norm(centre) - radius
p2 = centre * r2 / np.linalg.norm(centre)
angle = np.linspace(0, 2 * np.pi, 121)
with open(OUT / "balls.csv", "w") as f:
    f.write("l2x,l2y,l1x,l1y,cx,cy\n")
    for t in angle:
        c, d = np.cos(t), np.sin(t)
        e = c / (abs(c) + abs(d)), d / (abs(c) + abs(d))
        f.write(f"{r2 * c:.4f},{r2 * d:.4f},{r1 * e[0]:.4f},{r1 * e[1]:.4f},"
                f"{centre[0] + radius * c:.4f},{centre[1] + radius * d:.4f}\n")
with open(OUT / "points.csv", "w") as f:
    f.write("x,y\n")
    f.write(f"{centre[0]},{centre[1]}\n{p2[0]:.4f},{p2[1]:.4f}\n{p1[0]:.4f},{p1[1]:.4f}\n")
grid = np.linspace(0, 1, 101)
rng = np.random.default_rng(7)
rows = np.zeros((20, 2, grid.size))
for d in range(20):
    x, y = sample(25, rng)
    Z = powers(x)
    scale = Z.std(axis=0)
    rows[d, 0] = predict(*ridge(Z / scale, y, 1e-4), powers(grid) / scale)
    rows[d, 1] = predict(*ridge(Z / scale, y, 10.0), powers(grid) / scale)
with open(OUT / "curves.csv", "w") as f:
    f.write("x,truth," + ",".join(f"a{d}" for d in range(20)) + "," + ",".join(f"b{d}" for d in range(20)) + "\n")
    for i, g in enumerate(grid):
        low = [f"{v:.3f}" if abs(v) <= 3 else "nan" for v in rows[:, 0, i]]
        high = [f"{v:.3f}" for v in rows[:, 1, i]]
        f.write(f"{g:.3f},{np.sin(2 * np.pi * g):.3f}," + ",".join(low + high) + "\n")
print("touch", np.round(p2, 3), np.round(p1, 3))

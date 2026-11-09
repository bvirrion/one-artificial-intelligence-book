"""Chart data: the two orders of a rotation and a shear, and the true and buggy losses against slope."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

F = np.array([[0, 0], [1, 0], [1, 2], [2, 2], [2, 3], [1, 3], [1, 4], [3, 4], [3, 5], [0, 5], [0, 0]], dtype=float)
t = np.radians(30)
R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
S = np.array([[1.0, 0.75], [0.0, 1.0]])
with open(OUT / "orders.csv", "w", encoding="utf8") as f:
    f.write("x,y,shear_then_rotate_x,shear_then_rotate_y,rotate_then_shear_x,rotate_then_shear_y\n")
    for p in F:
        a, b = R @ S @ p, S @ R @ p
        f.write(f"{p[0]:.4f},{p[1]:.4f},{a[0]:.4f},{a[1]:.4f},{b[0]:.4f},{b[1]:.4f}\n")

rng = np.random.default_rng(5)
n = 200
x = rng.uniform(-1, 1, size=n)
y = 3.0 * x + 0.5 + 0.3 * rng.normal(size=n)
X = np.column_stack([x, np.ones(n)])
with open(OUT / "losses.csv", "w", encoding="utf8") as f:
    f.write("slope,true,buggy\n")
    for s in np.linspace(-1, 6, 141):
        p = X @ np.array([s, 0.5])
        f.write(f"{s:.3f},{((p - y) ** 2).mean():.5f},{((p[:, None] - y) ** 2).mean():.5f}\n")

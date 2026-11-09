"""Data for the charts: level curves with gradient arrows, slope against angle, and the additive error."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

with open(OUT / "levels.csv", "w") as f:
    f.write("x,y\n")
    for c in (1, 2, 4, 6, 9):
        for t in np.linspace(0, 2 * np.pi, 121):
            f.write(f"{np.sqrt(c) * np.cos(t):.4f},{np.sqrt(c / 2) * np.sin(t):.4f}\n")
        f.write("nan,nan\n")

with open(OUT / "arrows.csv", "w") as f:
    f.write("x,y,u,v\n")
    for c, t in ((4, 0.3), (4, 1.1), (4, 2.0), (4, 4.0), (4, 5.2), (9, 0.7), (9, 3.0), (1, 2.5), (9, 5.5)):
        x, y = np.sqrt(c) * np.cos(t), np.sqrt(c / 2) * np.sin(t)
        u, v = 2 * x, 4 * y
        size = 0.6 / np.hypot(u, v)
        f.write(f"{x:.4f},{y:.4f},{u * size:.4f},{v * size:.4f}\n")

g = np.array([4.0, 1.0 + np.cos(2.0)])
with open(OUT / "angle.csv", "w") as f:
    f.write("deg,slope\n")
    for d in range(0, 361, 5):
        t = np.radians(d)
        f.write(f"{d},{g @ [np.cos(t), np.sin(t)]:.5f}\n")


def fn(v):
    return v[0] ** 2 * v[1] + np.sin(v[1])


def grad(v):
    return np.array([2 * v[0] * v[1], v[0] ** 2 + np.cos(v[1])])


with open(OUT / "additive.csv", "w") as f:
    f.write("step,errora,errorb\n")
    a, b = np.array([1.0, 2.0]), np.array([-0.7, 1.3])
    for p in range(1, 41):
        s = 2.0 ** -p
        d = np.array([s, s / 2])
        f.write(f"{s:.6e},{abs(fn(a + d) - fn(a) - grad(a) @ d):.6e},{abs(fn(b + d) - fn(b) - grad(b) @ d):.6e}\n")

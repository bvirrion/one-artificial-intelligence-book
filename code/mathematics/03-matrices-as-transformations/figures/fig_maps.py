"""Chart data: F and a grid under each map, the columns as arrows, and the pixel rotation both ways."""
from pathlib import Path

import numpy as np
from sklearn.datasets import load_sample_image

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

F = np.array([[0, 0], [1, 0], [1, 2], [2, 2], [2, 3], [1, 3], [1, 4], [3, 4], [3, 5], [0, 5], [0, 0]], dtype=float)
t = np.radians(30)
MAPS = {
    "identity": np.eye(2),
    "scale": np.array([[2.0, 0.0], [0.0, 0.5]]),
    "rotation": np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]]),
    "shear": np.array([[1.0, 0.75], [0.0, 1.0]]),
    "mystery": np.array([[0.8, -0.6], [0.6, 0.8]]),
}


def wide(path, points):
    """One x column and one y column per map; a nan row breaks a line."""
    with open(path, "w", encoding="utf8") as f:
        f.write(",".join(f"{m}_x,{m}_y" for m in MAPS) + "\n")
        for p in points:
            cells = []
            for M in MAPS.values():
                q = M @ p
                cells += [f"{q[0]:.4f}", f"{q[1]:.4f}"]
            f.write(",".join(cells) + "\n")


grid = []
for x in range(4):
    grid += [np.array([x, 0.0]), np.array([x, 5.0]), np.array([np.nan, np.nan])]
for y in range(6):
    grid += [np.array([0.0, y]), np.array([3.0, y]), np.array([np.nan, np.nan])]
wide(OUT / "letter.csv", F)
wide(OUT / "grid.csv", grid)
wide(OUT / "col1.csv", [np.zeros(2), np.array([1.0, 0.0])])
wide(OUT / "col2.csv", [np.zeros(2), np.array([0.0, 1.0])])

crop = load_sample_image("china.jpg").mean(axis=2)[150:214, 200:264]
n = 64
centre = (n - 1) / 2
R = MAPS["rotation"]
HOLE = 300.0
OUTSIDE = 255.0
forward = np.full((n, n), np.nan)
for row in range(n):
    for col in range(n):
        x, y = R @ np.array([col - centre, row - centre]) + centre
        c, r = int(round(x)), int(round(y))
        if 0 <= r < n and 0 <= c < n:
            forward[r, c] = crop[row, col]
backward = np.full((n, n), OUTSIDE)
for row in range(n):
    for col in range(n):
        p = np.array([col - centre, row - centre])
        x, y = R.T @ p + centre
        c, r = int(round(x)), int(round(y))
        if 0 <= r < n and 0 <= c < n:
            backward[row, col] = crop[r, c]
        if np.isnan(forward[row, col]):
            inside = np.abs(R.T @ p).max() <= centre
            forward[row, col] = HOLE if inside else OUTSIDE
with open(OUT / "pixels.csv", "w", encoding="utf8") as f:
    f.write("x,y,crop,forward,backward\n")
    for row in range(n):
        for col in range(n):
            f.write(f"{col},{row},{crop[row, col]:.1f},{forward[row, col]:.1f},{backward[row, col]:.1f}\n")

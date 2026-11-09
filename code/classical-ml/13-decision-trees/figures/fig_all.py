"""Figures: impurity curves, accuracy against depth, a regression staircase, and a tree on a rotated boundary."""
import csv
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "steps"))
OUT = ROOT.parents[2] / "figdata/classical-ml/13-decision-trees"
OUT.mkdir(parents=True, exist_ok=True)

import numpy as np  # noqa: E402
from s01_impurity import entropy, gini  # noqa: E402
from s03_grow import grow  # noqa: E402
from s04_predict import predict  # noqa: E402
from s09_regression import staircase  # noqa: E402
from s12_rotated import table  # noqa: E402


def write(name, header, rows):
    with open(OUT / name, "w", newline="", encoding="utf8") as f:
        w = csv.writer(f)
        w.writerow(header)
        for row in rows:
            w.writerow([round(float(v), 4) for v in row])


p = np.linspace(0, 1, 101)
write("impurity.csv", ["p", "entropy", "gini", "error"],
      [(q, entropy([q, 1 - q]), gini([q, 1 - q]), min(q, 1 - q)) for q in p])

text = (ROOT / "outputs" / "s06_depth.txt").read_text(encoding="utf8")
rows = [m.groups() for m in re.finditer(r"^(\d+)\s+(\d+)\s+([\d.]+)\s+([\d.]+)$", text, re.M)]
write("depth.csv", ["depth", "leaves", "train", "test"], rows)

rng = np.random.default_rng(0)
x = rng.uniform(0, 6, 300)
y = np.sin(x) + rng.normal(0, 0.2, 300)
grid = np.linspace(0, 6, 601)
write("stairs.csv", ["x", "d1", "d3", "truth"],
      zip(grid, staircase(x, y, 1)(grid), staircase(x, y, 3)(grid), np.sin(grid), strict=True))
write("stairs_points.csv", ["x", "y"], zip(x[:120], y[:120], strict=True))

Xa, ya = table(45, 1000, 0)
tree = grow(Xa, ya, np.array([0, 1]))
side = np.linspace(-1, 1, 121)
gx, gy = np.meshgrid(side, side)
cells = predict(tree, np.c_[gx.ravel(), gy.ravel()], np.array([0, 1]))
write("rotated.csv", ["x", "y", "c"], zip(gx.ravel(), gy.ravel(), cells, strict=True))

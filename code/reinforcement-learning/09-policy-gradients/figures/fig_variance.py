"""Variance of each estimator relative to the whole return, median and range over 5 seeds, from s07's output."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/reinforcement-learning" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)
lines = (HERE / "outputs/s07_variance.txt").read_text(encoding="utf8").splitlines()[3:]
rows = ["estimator,y,median,low,high"]
for y, line in enumerate(lines):
    name, rest = line.split(" variance ")
    xs = np.array([float(x) for x in rest.split(" gap ")[0].split()])
    rows.append(f"{name.strip()},{y},{np.median(xs):.2f},{xs.min():.2f},{xs.max():.2f}")
(OUT / "variance.csv").write_text("\n".join(rows) + "\n", encoding="utf8")

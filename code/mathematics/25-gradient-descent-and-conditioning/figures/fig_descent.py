"""Data for the charts: paths on three bowls, loss against step, scaling, and the Rosenbrock paths."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s01_update import bowl, descend  # noqa: E402
from s06_least_squares import least_squares  # noqa: E402
from s07_units import people  # noqa: E402
from s11_rosenbrock import backtracking, fixed, grad, solve  # noqa: E402

for k in (1, 10, 100):
    f, g = bowl(k)
    path = descend(g, [10.0, 3.0 / np.sqrt(k)], 2 / (1 + k), 40)
    np.savetxt(OUT / f"path{k}.csv", path, delimiter=",", header="x,y", comments="", fmt="%.5f")

with open(OUT / "loss.csv", "w") as out:
    out.write("t,k10,k100,k1000,p10,p100,p1000\n")
    runs = []
    for k in (10, 100, 1000):
        f, g = bowl(k)
        runs.append(f(descend(g, [1.0, 1.0], 2 / (1 + k), 400)))
    for t in range(0, 401, 4):
        pred = [runs[i][0] * ((k - 1) / (k + 1)) ** (2 * t) for i, k in enumerate((10, 100, 1000))]
        out.write(f"{t}," + ",".join(f"{max(r[t], 1e-30):.4e}" for r in runs) + "," +
                  ",".join(f"{max(p, 1e-30):.4e}" for p in pred) + "\n")

x, y = people()
mean, sd = x[:, 1:].mean(axis=0), x[:, 1:].std(axis=0)
z = np.column_stack([np.ones(len(y)), (x[:, 1:] - mean) / sd])
best = least_squares(x, y)[0](np.linalg.lstsq(x, y, rcond=None)[0])
with open(OUT / "scaling.csv", "w") as out:
    out.write("t,raw,scaled\n")
    curves = []
    for data in (x, z):
        loss, gr, h = least_squares(data, y)
        top, w, curve = np.linalg.eigvalsh(h)[-1], np.zeros(3), []
        for _ in range(51):
            curve.append(loss(w) - best)
            w = w - gr(w) / top
        curves.append(curve)
    for t in range(51):
        out.write(f"{t},{max(curves[0][t], 1e-12):.4e},{max(curves[1][t], 1e-12):.4e}\n")

for name, step in (("fixed", fixed(0.002)), ("backtracking", backtracking)):
    v, state, path = np.array([-1.2, 1.0]), {"rate": 1.0}, []
    for t in range(12_000):
        if t % 25 == 0:
            path.append(v)
        v, _ = step(v, state)
    np.savetxt(OUT / f"rosen_{name}.csv", np.array(path), delimiter=",", header="x,y", comments="", fmt="%.5f")
print("ok", solve(fixed(0.002))[0], grad(np.array([1.0, 1.0])))

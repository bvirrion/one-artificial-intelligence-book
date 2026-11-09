"""Data for the charts: loss against passes, the floor against the rate, variance against B, the two basins."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s01_full import best_loss, gradient, loss, make_data  # noqa: E402
from s03_sgd import sgd  # noqa: E402
from s06_decreasing import sgd_schedule  # noqa: E402
from s12_two_basins import f, run  # noqa: E402

x, y = make_data()
best, n = best_loss(x, y), len(y)
marks = np.round(np.geomspace(0.001, 32, 46), 4)

curvatures = np.linalg.eigvalsh(2 * x.T @ x / n)
w, full = np.zeros(x.shape[1]), {}
for t in range(33):
    full[t] = loss(x, y, w) - best
    w = w - 2 / (curvatures[0] + curvatures[-1]) * gradient(x, y, w)
with open(OUT / "full.csv", "w") as out:
    out.write("passes,excess\n")
    for t, value in full.items():
        if t >= 1:
            out.write(f"{t},{value:.4e}\n")
for name, batch, rate in (("b32", 32, 0.1), ("b1", 1, 0.001)):
    _, record = sgd(x, y, batch, rate, 32, checkpoints=marks)
    with open(OUT / f"{name}.csv", "w") as out:
        out.write("passes,excess\n")
        for p, value in record.items():
            out.write(f"{max(p, 0.001):.4f},{value - best:.4e}\n")
_, record = sgd_schedule(x, y, 32, lambda t: 0.1 / (1 + t / (n // 32)), 32, checkpoints=(1, 2, 4, 8, 16, 32))
with open(OUT / "decreasing.csv", "w") as out:
    out.write("passes,excess\n")
    for p, value in record.items():
        out.write(f"{p},{value - best:.4e}\n")

spread = np.trace(x.T @ x) / n
with open(OUT / "floor.csv", "w") as out:
    out.write("rate,measured,predicted\n")
    for rate in np.geomspace(0.003, 0.3, 9):
        _, record = sgd(x, y, 32, rate, 8, checkpoints=np.arange(7.0, 8.0001, 0.05))
        out.write(f"{rate:.5f},{np.mean(list(record.values())) - best:.4e},{rate * best * spread / 32:.4e}\n")

rng = np.random.default_rng(4)
w_best = np.linalg.lstsq(x, y, rcond=None)[0]
with open(OUT / "variance.csv", "w") as out:
    out.write("batch,zero,optimum\n")
    for batch in (1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024):
        values = []
        for w in (np.zeros(x.shape[1]), w_best):
            g = gradient(x, y, w)
            draws = np.array([gradient(x[i], y[i], w) for i in rng.integers(0, n, size=(1000, batch))])
            values.append(np.mean(np.sum((draws - g) ** 2, axis=1)))
        out.write(f"{batch},{values[0]:.4e},{values[1]:.4e}\n")

grid = np.linspace(-1.6, 1.6, 161)
np.savetxt(OUT / "well.csv", np.column_stack([grid, f(grid)]), delimiter=",", header="w,f", comments="", fmt="%.5f")
for name, noise, rate in (("ends_small", 2.0, 0.03), ("ends_large", 8.0, 0.03)):
    ends = np.array([run(noise, rate, seed=s)[0] for s in range(100)])
    np.savetxt(OUT / f"{name}.csv", np.column_stack([ends, f(ends)]), delimiter=",", header="w,f", comments="",
               fmt="%.5f")
print("ok")

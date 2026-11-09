"""Figure data for chapter 26: prior draws, bands for three length-scales, the record's forecasts, the cubic cost."""
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s05_noise import condition, draw, rbf, sample  # noqa: E402
from s09_kernels import matern32, periodic  # noqa: E402
from s10_record import fit, forecast, record  # noqa: E402
from s12_quadratic import composite  # noqa: E402


def save(name, rows, header, fmt="%.4f"):
    np.savetxt(OUT / name, rows, delimiter=",", header=header, comments="", fmt=fmt)


x = np.linspace(0, 10, 201)
for name, kernel in (("rbf", rbf), ("matern", matern32), ("periodic", periodic),
                     ("local", lambda a, b: periodic(a, b) * rbf(a, b, 5.0))):
    f = draw(kernel(x, x) + 1e-8 * np.eye(len(x)), 3, seed=2)
    save(f"prior_{name}.csv", np.column_stack([x, f]), "x,f0,f1,f2")

xs, ys = sample()
save("points.csv", np.column_stack([xs, ys]), "x,y")
grid = np.linspace(0, 12, 241)
for length, name in ((0.1, "short"), (1.0, "right"), (10.0, "long")):
    mean, cov = condition(xs, ys, grid, lambda a, b: rbf(a, b, length), noise=0.3)  # noqa: B023
    half = 1.6449 * np.sqrt(np.clip(np.diag(cov), 0, None))
    rows = np.column_stack([grid, mean, mean - half, mean + half, np.sin(grid)])
    save(f"band_{name}.csv", rows, "x,mean,lo,hi,truth")

t, y = record()
train = t < 2010
level = y[train].mean()
recent = t >= 2000
save("record.csv", np.column_stack([t[recent], y[recent]]), "t,y")
kernel = lambda a, b, scale, length: rbf(a, b, length, scale)  # noqa: E731
short = lambda a, b, scale: rbf(a, b, 1.0, scale)  # noqa: E731
(s1, n1), _ = fit(short, t[train], y[train] - level, start=(10.0, 1.0))
fitted, _ = fit(kernel, t[train], y[train] - level, start=(10.0, 5.0, 1.0))
quad, _ = fit(composite, t[train], y[train] - level, start=(30.0, 20.0, 3.0, 1.0, 50.0, 0.5, 1.0, 0.2))
for name, kern, params in (("short", kernel, (s1, 1.0, n1)), ("rbf", kernel, fitted), ("quad", composite, quad)):
    mean, sd = forecast(kern, params, t[train], y[train] - level, t[~train])
    mean = mean + level
    save(f"forecast_{name}.csv", np.column_stack([t[~train], mean, mean - 1.6449 * sd, mean + 1.6449 * sd]),
         "t,mean,lo,hi")

lines = (HERE / "outputs" / "s14_cubic.txt").read_text(encoding="utf8")
pairs = [(int(n), float(s)) for n, s in re.findall(r"n = +(\d+): Cholesky ([\d.]+) s", lines)]
save("cubic.csv", np.array(pairs), "n,seconds", fmt="%.4g")
n_last, s_last = pairs[-1]
ref = np.array([[n, s_last * (n / n_last) ** 3] for n in (500, 8000)])
save("cubic_ref.csv", ref, "n,seconds", fmt="%.4g")
print(np.round(quad, 3))

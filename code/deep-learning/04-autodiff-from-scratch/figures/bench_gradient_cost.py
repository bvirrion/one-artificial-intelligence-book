"""Measured data for the cost chart: time of one gradient against the number of parameters, three ways.

Not run by tools/figdata.sh, as its digits depend on the machine and on its load.
"""
import contextlib
import csv
import gc
import io
import os
import platform
import runpy
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "deep-learning" / HERE.name
SAMPLES = 8


def load(step):
    with contextlib.redirect_stdout(io.StringIO()):
        return runpy.run_path(str(HERE / "steps" / step), run_name="bench")


def finite_differences(w, x):
    def loss(a):
        return np.mean((a @ x) ** 2)

    g = np.zeros_like(w)
    for i in np.ndindex(w.shape):
        up, down = w.copy(), w.copy()
        up[i] += 1e-6
        down[i] -= 1e-6
        g[i] = (loss(up) - loss(down)) / 2e-6
    return g


def scalar_engine(ns, w, x):
    V = ns["Value"]
    W = [[V(float(v)) for v in row] for row in w]
    total = V(0.0)
    d, m = w.shape[0], x.shape[1]
    for i in range(d):
        for j in range(m):
            e = V(0.0)
            for k in range(w.shape[1]):
                e = e + W[i][k] * V(float(x[k, j]))
            total = total + e * e
    ns["backward"](total / float(d * m))
    return np.array([[v.grad for v in row] for row in W])


def tensor_engine(ns, w, x):
    T = ns["Tensor"]
    W = T(w)
    y = W @ T(x)
    ns["backward"]((y * y).mean())
    return W.grad


def timed(fn, limit=2.0):
    runs, total = 0, 0.0
    best = float("inf")
    while total < limit and runs < 200:
        start = time.perf_counter()
        fn()
        took = time.perf_counter() - start
        best, total, runs = min(best, took), total + took, runs + 1
        if took > limit:
            break
    return best


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    scal, tens = load("s11_scalar_cost.py"), load("s19_property_shapes.py")
    rng = np.random.default_rng(0)
    with (OUT / "measured_gradient_cost.csv").open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(["n", "finite", "scalar", "scalar_nogc", "tensor"])
        for d in (4, 8, 16, 32, 64, 128, 256):
            w, x = rng.normal(size=(d, d)), rng.normal(size=(d, SAMPLES))
            g = tensor_engine(tens, w, x)
            assert np.allclose(g, 2 * (w @ x) @ x.T / (d * SAMPLES))
            row = [d * d]
            row.append(f"{timed(lambda w=w, x=x: finite_differences(w, x)):.6f}" if d <= 256 else "nan")
            row.append(f"{timed(lambda w=w, x=x: scalar_engine(scal, w, x)):.6f}" if d <= 128 else "nan")
            gc.disable()
            row.append(f"{timed(lambda w=w, x=x: scalar_engine(scal, w, x)):.6f}" if d <= 128 else "nan")
            gc.enable()
            row.append(f"{timed(lambda w=w, x=x: tensor_engine(tens, w, x)):.6f}")
            out.writerow(row)
    (OUT / "measured_gradient_cost.meta").write_text(
        f"machine {platform.processor() or platform.machine()}; OMP_NUM_THREADS={os.environ.get('OMP_NUM_THREADS')}\n",
        encoding="utf8")


if __name__ == "__main__":
    main()

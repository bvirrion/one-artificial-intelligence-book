"""Data for the charts: Taylor approximations and errors; three surfaces; x against t in five regimes."""
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

with open(OUT / "taylor.csv", "w") as f:
    f.write("t,exp,one,two,three\n")
    for t in np.linspace(-2, 2, 81):
        f.write(f"{t:.3f},{math.exp(t):.5f},{1 + t:.5f},{1 + t + t * t / 2:.5f},{1 + t + t * t / 2 + t ** 3 / 6:.5f}\n")

with open(OUT / "taylor_error.csv", "w") as f:
    f.write("t,one,two,three\n")
    for k in range(0, 15):
        t = 2.0 ** (-k)
        errors = [abs(math.exp(t) - sum(t ** j / math.factorial(j) for j in range(o + 1))) for o in (1, 2, 3)]
        f.write(f"{t:.6e},{errors[0]:.6e},{errors[1]:.6e},{errors[2]:.6e}\n")

# level curves of (a x^2 + b y^2), for the minimum (and maximum: the same curves), and of the saddle x^2 - y^2 / 2.
with open(OUT / "ellipses.csv", "w") as f:
    f.write("x,y\n")
    for c in (0.5, 1, 2, 3):
        for t in np.linspace(0, 2 * np.pi, 91):
            f.write(f"{np.sqrt(c) * np.cos(t):.4f},{np.sqrt(c / 2) * np.sin(t):.4f}\n")
        f.write("nan,nan\n")
with open(OUT / "hyperbolas.csv", "w") as f:
    f.write("x,y\n")
    for c in (0.5, 1, 2, 3):
        for sx in (1, -1):
            for s in np.linspace(-2.2, 2.2, 45):
                x, y = sx * np.sqrt(c) * np.cosh(s), np.sqrt(c * 2) * np.sinh(s)
                if abs(x) <= 2.5 and abs(y) <= 2.5:
                    f.write(f"{x:.4f},{y:.4f}\n")
            f.write("nan,nan\n")
        for sy in (1, -1):
            for s in np.linspace(-2.2, 2.2, 45):
                x, y = np.sqrt(c) * np.sinh(s), sy * np.sqrt(c * 2) * np.cosh(s)
                if abs(x) <= 2.5 and abs(y) <= 2.5:
                    f.write(f"{x:.4f},{y:.4f}\n")
            f.write("nan,nan\n")

with open(OUT / "regimes.csv", "w") as f:
    factors = (0.1, 0.5, 0.8, 1.0, 1.1)
    f.write("t," + ",".join(f"f{i}" for i in range(5)) + "\n")
    xs = [1.0] * 5
    for t in range(13):
        f.write(f"{t}," + ",".join(f"{x:.5f}" for x in xs) + "\n")
        xs = [x - c * 2 * x for x, c in zip(xs, factors, strict=True)]

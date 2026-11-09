"""Multiplications for the full Jacobian of a chain of width 1000, against one vector-Jacobian product."""
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

WIDTH = 1000
with open(OUT / "operations.csv", "w") as f:
    f.write("depth,full,vjp\n")
    for depth in (2, 3, 5, 10, 20, 50, 100, 200, 500, 1000):
        f.write(f"{depth},{(depth - 1) * WIDTH ** 3},{depth * WIDTH ** 2}\n")

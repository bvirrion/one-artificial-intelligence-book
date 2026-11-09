"""Data for the chapter's charts: the V curve, and the kink."""
import math
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

x, exact = 1.0, math.cos(1.0)
with open(OUT / "vcurve.csv", "w") as f:
    f.write("h,forward,central\n")
    for p in range(4, 57):
        h = 10.0 ** (-p / 4)
        forward = abs((math.sin(x + h) - math.sin(x)) / h - exact)
        central = abs((math.sin(x + h) - math.sin(x - h)) / (2 * h) - exact)
        f.write(f"{h:.6e},{forward:.6e},{central:.6e}\n")

with open(OUT / "secants.csv", "w") as f:
    f.write("x,curve,h1,h05,h02,tangent\n")
    for i in range(0, 41):
        t = 0.5 + i * 0.075
        lines = [1.0 + (2.0 + h) * (t - 1.0) for h in (1.5, 0.8, 0.3)]
        f.write(f"{t:.3f},{t * t:.4f},{lines[0]:.4f},{lines[1]:.4f},{lines[2]:.4f},{1.0 + 2.0 * (t - 1.0):.4f}\n")

with open(OUT / "kink.csv", "w") as f:
    f.write("x,abs,forward,central\n")
    for i in range(0, 41):
        t = -1.0 + i * 0.05
        f.write(f"{t:.3f},{abs(t):.3f},{t:.3f},0.000\n")

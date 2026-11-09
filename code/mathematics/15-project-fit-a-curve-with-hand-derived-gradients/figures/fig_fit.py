"""Data for the charts: the data with the fit, the two loss curves, the broken run, and the hold-out."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(15)
t = 1960 + np.arange(720) / 12
T = (t - 1990) / 10
y = 340 + 16 * T + 1.2 * T ** 2 + 3 * np.sin(2 * np.pi * t + 1.0) + rng.normal(scale=0.3, size=720)
Y = (y - 360) / 10
TRAIN = t < 2015


def model(p):
    a, b, c, A, phi = p
    return a + b * T + c * T ** 2 + A * np.sin(2 * np.pi * t + phi)


def grad(p, flip=1.0, mask=None):
    a, b, c, A, phi = p
    w = np.ones(720) if mask is None else mask.astype(float)
    e = (model(p) - Y) * w
    s, co = np.sin(2 * np.pi * t + phi), np.cos(2 * np.pi * t + phi)
    g = np.array([e.sum(), (e * T).sum(), (e * T ** 2).sum(), (e * s).sum(), flip * (e * A * co).sum()])
    return 2 * g / w.sum()


def run(flip=1.0, mask=None, keep=None, steps=10000, start=(0.0, 0.0, 0.0, 0.1, 0.0)):
    p = np.array(start)
    rows = []
    for step in range(steps + 1):
        if step in keep:
            rows.append((step, ((model(p) - Y) ** 2).mean(), p[3], p[4]))
        p = p - 0.02 * grad(p, flip, mask)
    return p, rows


MARKS = sorted({int(v) for v in np.logspace(0, 4, 60)})
good, good_rows = run(keep=MARKS)
bad, bad_rows = run(flip=-1.0, keep=MARKS)
with open(OUT / "loss.csv", "w") as f:
    f.write("step,right,wrong,A,phi\n")
    for g, b in zip(good_rows, bad_rows, strict=True):
        f.write(f"{g[0]},{g[1]:.6e},{b[1]:.6e},{10 * b[2]:.4f},{b[3]:.4f}\n")

with open(OUT / "fit.csv", "w") as f:
    f.write("t,y,fit\n")
    for a, b, c in zip(t, y, 360 + 10 * model(good), strict=True):
        f.write(f"{a:.3f},{b:.3f},{c:.3f}\n")

fitted, _ = run(mask=TRAIN, keep=())
p = np.zeros(5)
for _ in range(10000):
    p = p - 0.02 * grad(p, 1.0, TRAIN) * np.array([1, 1, 1, 0, 0])
last = t >= 2015
with open(OUT / "holdout.csv", "w") as f:
    f.write("t,y,whole,trend\n")
    for a, b, c, d in zip(t[last], y[last], (360 + 10 * model(fitted))[last], (360 + 10 * model(p))[last], strict=True):
        f.write(f"{a:.3f},{b:.3f},{c:.3f},{d:.3f}\n")
with open(OUT / "residuals.csv", "w") as f:
    f.write("t,res\n")
    for a, b in zip(t, y - (360 + 10 * model(fitted)), strict=True):
        f.write(f"{a:.3f},{b:.4f}\n")

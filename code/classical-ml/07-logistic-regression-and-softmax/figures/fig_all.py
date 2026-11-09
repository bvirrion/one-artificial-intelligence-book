"""Boundary, loss curves, the softmax weights as images, and XOR."""
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_blobs import blobs  # noqa: E402
from s02_loss import log_loss  # noqa: E402
from s03_gradient import gradient  # noqa: E402
from s04_descent import descend  # noqa: E402
from s06_scale import standardise, table  # noqa: E402
from s08_softmax import digit_table, train_softmax  # noqa: E402

warnings.simplefilter("ignore")
OUT = ROOT / "figdata/classical-ml/07-logistic-regression-and-softmax"
OUT.mkdir(parents=True, exist_ok=True)
X, y = blobs()
w, b = descend(X, y)
with open(OUT / "blobs.csv", "w") as f:
    f.write("x1,x2,label\n")
    for (p, q), c in zip(X, y, strict=True):
        f.write(f"{p:.3f},{q:.3f},{c}\n")
with open(OUT / "lines.csv", "w") as f:
    f.write("x1,mid,high,low\n")
    for p in np.linspace(-5, 5, 41):
        row = [(z - b - w[0] * p) / w[1] for z in (0.0, np.log(9), -np.log(9))]
        f.write(f"{p:.2f}," + ",".join(f"{v:.3f}" for v in row) + "\n")
X_raw, y_c, X_new_raw, _ = table()
X_s, _ = standardise(X_raw, X_new_raw)


def curve(data, rate, steps=5000):
    u, v = np.zeros(data.shape[1]), 0.0
    out = {}
    for step in range(1, steps + 1):
        g, gv = gradient(u, v, data, y_c)
        u, v = u - rate * g, v - rate * gv
        if step in KEEP:
            out[step] = log_loss(u, v, data, y_c)
    return out


KEEP = sorted({int(round(10 ** (k / 8))) for k in range(0, 30)})
scaled, raw = curve(X_s, 0.5), curve(X_raw, 1e-5)
with open(OUT / "curves.csv", "w") as f:
    f.write("step,scaled,raw\n")
    for step in KEEP:
        f.write(f"{step},{scaled[step]:.5f},{raw[step]:.5f}\n")
X_d, y_d, _, _ = digit_table()
W = train_softmax(X_d, y_d)
with open(OUT / "weights.csv", "w") as f:
    f.write("digit,row,col,w\n")
    for digit in range(10):
        for i in range(64):
            f.write(f"{digit},{7 - i // 8},{i % 8},{W[i, digit]:.3f}\n")
for digit in range(10):
    with open(OUT / f"weights{digit}.csv", "w") as f:
        f.write("col,row,w\n")
        for r in range(8):
            for c in range(8):
                f.write(f"{c},{7 - r},{W[r * 8 + c, digit]:.3f}\n")
rng = np.random.default_rng(3)
Z = rng.uniform(-1, 1, (400, 2))
t = ((Z[:, 0] > 0) ^ (Z[:, 1] > 0)).astype(int)
w1, b1 = descend(Z, t, rate=0.5, steps=2000)
wide = np.column_stack([Z, Z[:, 0] * Z[:, 1]])
w2, b2 = descend(wide, t, rate=0.5, steps=2000)
with open(OUT / "xor.csv", "w") as f:
    f.write("x1,x2,flat,product\n")
    flat, product = (Z[:200] @ w1 + b1 > 0).astype(int), (wide[:200] @ w2 + b2 > 0).astype(int)
    for (p, q), a, c in zip(Z[:200], flat, product, strict=True):
        f.write(f"{p:.3f},{q:.3f},{a},{c}\n")
print("largest weight size", np.abs(W).max())

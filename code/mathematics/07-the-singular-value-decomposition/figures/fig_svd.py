"""Chart data: the circle at three stages, the table's singular values, and amplification against condition number."""
import re
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
ROOT = HERE.parents[2]
OUT = ROOT / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

A = np.array([[2.0, 1.0], [0.0, 1.5]])
U, S, Vh = np.linalg.svd(A)
t = np.linspace(0, 2 * np.pi, 121)
c = np.column_stack([np.cos(t), np.sin(t)])
stage1 = c @ Vh.T
stage2 = stage1 * S
stage3 = stage2 @ U.T
with open(OUT / "stages.csv", "w", encoding="utf8") as f:
    f.write("x0,y0,x1,y1,x2,y2,x3,y3\n")
    for row in zip(c, stage1, stage2, stage3, strict=True):
        f.write(",".join(f"{v:.4f}" for p in row for v in p) + "\n")
axes = {
    "a0": (Vh[0], Vh[1]),
    "a1": (np.array([1.0, 0.0]), np.array([0.0, 1.0])),
    "a2": (np.array([S[0], 0.0]), np.array([0.0, S[1]])),
    "a3": (S[0] * U[:, 0], S[1] * U[:, 1]),
}
with open(OUT / "axes.csv", "w", encoding="utf8") as f:
    f.write(",".join(f"{k}_{j}" for k in axes for j in ("ux", "uy", "wx", "wy")) + "\n")
    f.write(",".join("0.0000" for _ in range(16)) + "\n")
    f.write(",".join(f"{v:.4f}" for pair in axes.values() for p in pair for v in p) + "\n")

words = re.findall(r"[a-z]+", (ROOT / "data/language-models/one_course_sample.txt").read_text(encoding="utf8").lower())
vocab = [w for w, _ in Counter(words).most_common(2000)]
index = {w: i for i, w in enumerate(vocab)}
column = {w: i for i, w in enumerate(vocab[50:550])}
table = np.zeros((2000, 500))
for i, w in enumerate(words):
    if w in index:
        for ctx in words[max(0, i - 2) : i] + words[i + 1 : i + 3]:
            if ctx in column:
                table[index[w], column[ctx]] += 1
s = np.linalg.svd(table, compute_uv=False)
with open(OUT / "table_values.csv", "w", encoding="utf8") as f:
    f.write("k,sigma\n")
    for k, v in enumerate(s, start=1):
        f.write(f"{k},{v:.5f}\n")


def hilbert(n):
    return np.array([[1.0 / (i + j + 1) for j in range(n)] for i in range(n)])


rng = np.random.default_rng(4)
with open(OUT / "amplification.csv", "w", encoding="utf8") as f:
    f.write("n,cond,worst,typical\n")
    for n in range(2, 11):
        H = hilbert(n)
        u, sv, vh = np.linalg.svd(H)
        x = vh[0]
        b = H @ x
        db = 1e-12 * u[:, -1]
        moved = np.linalg.solve(H, b + db) - x
        worst = (np.linalg.norm(moved) / np.linalg.norm(x)) / (np.linalg.norm(db) / np.linalg.norm(b))
        rates = []
        for _ in range(200):
            dr = rng.normal(size=n)
            dr = 1e-12 * dr / np.linalg.norm(dr)
            m = np.linalg.solve(H, b + dr) - x
            rates.append((np.linalg.norm(m) / np.linalg.norm(x)) / (1e-12 / np.linalg.norm(b)))
        f.write(f"{n},{sv[0] / sv[-1]:.5g},{worst:.5g},{np.median(rates):.5g}\n")

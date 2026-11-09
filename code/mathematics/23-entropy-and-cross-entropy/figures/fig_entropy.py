"""Data for the charts: a coin's entropy, Huffman against entropy, and cross-entropy against q."""
import sys
from pathlib import Path

import numpy as np
from scipy.special import xlogy

HERE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s06_huffman import huffman  # noqa: E402


def bits(p):
    return -xlogy(p, p).sum() / np.log(2)


p = np.linspace(0, 1, 201)
with open(OUT / "coin.csv", "w") as f:
    f.write("p,h\n")
    for x in p:
        f.write(f"{x:.3f},{bits(np.array([x, 1 - x])):.5f}\n")

# the tree drawn in the chapter
tree = {"A": 0.45, "B": 0.25, "C": 0.15, "D": 0.10, "E": 0.05}
code = huffman(list(tree), list(tree.values()))
mean = sum(q * len(code[s]) for s, q in tree.items())
print("tree:", code, f"H = {bits(np.array(list(tree.values()))):.4f}", f"L = {mean:.4f}")

rng = np.random.default_rng(23)
with open(OUT / "bound.csv", "w") as f:
    f.write("h,l\n")
    for _ in range(300):
        k = int(rng.integers(2, 33))
        q = rng.dirichlet(np.full(k, 10 ** rng.uniform(-1.5, 1)))
        q = q[q > 0]
        c = huffman(list(range(len(q))), q)
        f.write(f"{bits(q):.5f},{sum(qi * len(c[i]) for i, qi in enumerate(q)):.5f}\n")

q = np.linspace(0.005, 0.995, 199)
with open(OUT / "cross.csv", "w") as f:
    f.write("q,ce03,ce08\n")
    for x in q:
        ce = [-(t * np.log2(x) + (1 - t) * np.log2(1 - x)) for t in (0.3, 0.8)]
        f.write(f"{x:.3f},{ce[0]:.5f},{ce[1]:.5f}\n")
print(f"H(0.3) = {bits(np.array([0.3, 0.7])):.4f}   H(0.8) = {bits(np.array([0.8, 0.2])):.4f}")

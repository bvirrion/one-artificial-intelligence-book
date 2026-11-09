"""Data for the charts: running means, error against N, CLT panels, and a narrow proposal."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(3)
cauchy = rng.standard_cauchy(1_000_000)
normal = rng.normal(size=1_000_000)
idx = np.arange(1, 1_000_001)
rc, rn = np.cumsum(cauchy) / idx, np.cumsum(normal) / idx
keep = sorted({int(v) for v in np.logspace(1, 6, 400)})
with open(OUT / "running.csv", "w") as f:
    f.write("n,normal,cauchy\n")
    for i in keep:
        f.write(f"{i},{rn[i - 1]:.5f},{rc[i - 1]:.5f}\n")

rng = np.random.default_rng(1)
with open(OUT / "error.csv", "w") as f:
    f.write("n,error,theory\n")
    for n in np.unique(np.logspace(1, 5, 17).astype(int)):
        heads = rng.binomial(n, 0.5, size=400)
        f.write(f"{n},{np.sqrt(((heads / n - 0.5) ** 2).mean()):.6f},{0.5 / np.sqrt(n):.6f}\n")

rng = np.random.default_rng(4)
edges = np.arange(-4, 4.01, 0.25)
centres = (edges[:-1] + edges[1:]) / 2
table = {}
for n in (1, 2, 5, 30):
    z = (rng.exponential(1.0, size=(200_000, n)).sum(axis=1) - n) / np.sqrt(n)
    table[n], _ = np.histogram(z, bins=edges, density=True)
with open(OUT / "clt.csv", "w") as f:
    f.write("x,n1,n2,n5,n30,gauss\n")
    for i, c in enumerate(centres):
        g = np.exp(-0.5 * c * c) / np.sqrt(2 * np.pi)
        f.write(f"{c:.3f},{table[1][i]:.4f},{table[2][i]:.4f},{table[5][i]:.4f},{table[30][i]:.4f},{g:.4f}\n")

grid = np.linspace(-4, 4, 321)
with open(OUT / "proposal.csv", "w") as f:
    f.write("x,target,integrand,proposal,weight\n")
    for x in grid:
        p = np.exp(-0.5 * x * x) / np.sqrt(2 * np.pi)
        q = np.exp(-0.5 * (x / 0.3) ** 2) / (0.3 * np.sqrt(2 * np.pi))
        w = min(p / q, 1e6)
        f.write(f"{x:.4f},{p:.5f},{x * x * p:.5f},{q:.5f},{w:.5g}\n")

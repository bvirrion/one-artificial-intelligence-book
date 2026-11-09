"""Data for the charts: density and histogram, three clouds and their ellipses, a slice, and the shell."""
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(0)
x = rng.normal(size=2_000)
heights, edges = np.histogram(x, bins=np.arange(-4, 4.01, 0.25), density=True)
with open(OUT / "histogram.csv", "w") as f:
    f.write("x,height\n")
    for left, h in zip(edges[:-1], heights, strict=True):
        f.write(f"{left + 0.125:.3f},{h:.5f}\n")
grid = np.linspace(-4, 4, 161)
with open(OUT / "density.csv", "w") as f:
    f.write("x,p\n")
    for v in grid:
        f.write(f"{v:.3f},{np.exp(-0.5 * v ** 2) / np.sqrt(2 * np.pi):.5f}\n")

covariances = {
    "round": np.array([[1.0, 0.0], [0.0, 1.0]]),
    "stretched": np.array([[2.5, 0.0], [0.0, 0.4]]),
    "tilted": np.array([[2.0, 1.2], [1.2, 1.0]]),
}
angle = np.linspace(0, 2 * np.pi, 121)
circle = np.column_stack([np.cos(angle), np.sin(angle)])
for name, S in covariances.items():
    L = np.linalg.cholesky(S)
    cloud = rng.normal(size=(600, 2)) @ L.T
    np.savetxt(OUT / f"cloud_{name}.csv", cloud, delimiter=",", header="x,y", comments="", fmt="%.4f")
    with open(OUT / f"ellipse_{name}.csv", "w") as f:
        f.write("x1,y1,x2,y2\n")
        for one, two in zip(circle @ L.T, 2 * circle @ L.T, strict=True):
            f.write(f"{one[0]:.4f},{one[1]:.4f},{two[0]:.4f},{two[1]:.4f}\n")
    values, vectors = np.linalg.eigh(S)
    with open(OUT / f"axes_{name}.csv", "w") as f:
        f.write("x,y\n")
        for tip in (2 * np.sqrt(values[0]) * vectors[:, 0], (0, 0), 2 * np.sqrt(values[1]) * vectors[:, 1]):
            f.write(f"{tip[0]:.4f},{tip[1]:.4f}\n")

mu = np.array([1.0, -1.0])
S = covariances["tilted"]
points = rng.multivariate_normal(mu, S, size=1_500)
np.savetxt(OUT / "slice_cloud.csv", points, delimiter=",", header="x,y", comments="", fmt="%.4f")
slope = S[0, 1] / S[1, 1]
with open(OUT / "slice_line.csv", "w") as f:
    f.write("x2,mean\n")
    for b in (-4.5, 2.5):
        f.write(f"{b},{mu[0] + slope * (b - mu[1]):.4f}\n")
many = rng.multivariate_normal(mu, S, size=4_000_000)
rows = []
for b in np.arange(-3.0, 1.01, 0.5):
    kept = many[np.abs(many[:, 1] - b) < 0.02, 0]
    rows.append((b, kept.mean(), kept.std()))
np.savetxt(OUT / "slice_means.csv", rows, delimiter=",", header="x2,mean,std", comments="", fmt="%.4f")

edges = np.arange(0, 36.01, 0.25)
with open(OUT / "shell.csv", "w") as f:
    table = {}
    for d in (2, 10, 100, 1000):
        norms = np.linalg.norm(rng.normal(size=(20_000, d)), axis=1)
        table[d], _ = np.histogram(norms, bins=edges, density=True)
    f.write("r,d2,d10,d100,d1000\n")
    for i in range(len(edges) - 1):
        heights = ",".join(f"{table[d][i]:.4f}" for d in (2, 10, 100, 1000))
        f.write(f"{edges[i] + 0.125:.3f},{heights}\n")

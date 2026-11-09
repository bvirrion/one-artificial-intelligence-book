"""Data for the charts: likelihoods, interval coverage, bootstrap distributions and 100 intervals."""
from pathlib import Path

import numpy as np
from scipy.stats import t

HERE = Path(__file__).resolve().parent.parent
OUT = HERE.parents[2] / "figdata" / "mathematics" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

p = np.linspace(0.4, 0.95, 551)
with open(OUT / "likelihood.csv", "w") as f:
    f.write("p,n10,n100,n1000\n")
    curves = []
    for n in (10, 100, 1_000):
        heads = 0.7 * n
        log_l = heads * np.log(p) + (n - heads) * np.log(1 - p)
        curves.append(np.exp(log_l - log_l.max()))
    for i, value in enumerate(p):
        f.write(f"{value:.3f},{curves[0][i]:.5f},{curves[1][i]:.5f},{curves[2][i]:.5f}\n")

with open(OUT / "coverage.csv", "w") as f:
    f.write("n,z,t\n")
    for n in range(2, 31):
        f.write(f"{n},{2 * t.cdf(1.96, n - 1) - 1:.5f},0.95\n")

rng = np.random.default_rng(14)
x = rng.random(50)
idx = rng.integers(0, 50, size=(10_000, 50))
for name, values, lo, hi, width in (("boot_mean", x[idx].mean(axis=1), 0.3, 0.7, 0.01),
                                    ("boot_max", x[idx].max(axis=1), 0.85, 1.01, 0.004)):
    edges = np.arange(lo, hi + width / 2, width)
    counts, _ = np.histogram(values, bins=edges)
    with open(OUT / f"{name}.csv", "w") as f:
        f.write("x,share\n")
        for c, k in zip((edges[:-1] + edges[1:]) / 2, counts, strict=True):
            f.write(f"{c:.4f},{k / values.size:.5f}\n")
with open(OUT / "boot_marks.csv", "w") as f:
    f.write("mean,max\n")
    f.write(f"{x.mean():.5f},{x.max():.5f}\n")

rng = np.random.default_rng(11)
n, truth = 20, 5.0
x = rng.normal(truth, 2.0, size=(100, n))
half = t.ppf(0.975, n - 1) * x.std(axis=1, ddof=1) / np.sqrt(n)
low, high = x.mean(axis=1) - half, x.mean(axis=1) + half
missed = (low > truth) | (high < truth)
for name, keep in (("hits", ~missed), ("misses", missed)):
    with open(OUT / f"intervals_{name}.csv", "w") as f:
        f.write("k,low,mid,high\n")
        for k in np.flatnonzero(keep):
            f.write(f"{k},{low[k]:.4f},{(low[k] + high[k]) / 2:.4f},{high[k]:.4f}\n")
print("missed", np.flatnonzero(missed).tolist())

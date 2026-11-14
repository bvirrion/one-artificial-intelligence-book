"""Chart data for ch. 12 (s01, s02): the noisy count on two neighbouring datasets, 140 and 139, with Laplace noise
at epsilon 1. ratio.csv: answer, with, without (the share of 1,000,000 answers in each bin of width one), ratio
(where both bins hold at least 2,000 answers, else empty)."""
import csv
from pathlib import Path

import numpy as np
from lab.dp import laplace

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/12-differential-privacy-and-federated-learning"


def main():
    rng = np.random.default_rng(0)
    edges = np.arange(130.5, 149.5, 1.0)
    a = np.histogram(laplace(np.full(1_000_000, 140.0), 1, 1.0, rng), edges)[0]
    b = np.histogram(laplace(np.full(1_000_000, 139.0), 1, 1.0, rng), edges)[0]
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "ratio.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["answer", "with", "without", "ratio"])
        for k in range(len(a)):
            ratio = f"{a[k] / b[k]:.4f}" if min(a[k], b[k]) >= 2000 else ""
            w.writerow([int(edges[k] + 0.5), f"{a[k] / 1e6:.5f}", f"{b[k] / 1e6:.5f}", ratio])


if __name__ == "__main__":
    main()

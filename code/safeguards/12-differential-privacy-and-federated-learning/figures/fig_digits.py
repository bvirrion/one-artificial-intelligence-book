"""Chart data for ch. 12 (s07): DP-SGD on the digits, test accuracy against epsilon for three seeds.
digits.csv: sigma, eps, mean, low, high (accuracy over seeds 0, 1, 2) for noise multipliers 0.5 to 8;
flat.csv: eps (the chart's two edges), plain (no clipping, no noise), clip (clipping, no noise), means over the
same seeds, drawn as horizontal lines."""
import csv
import math
from pathlib import Path

import _path  # noqa: F401
from digits import accuracy, train_dp
from lab.dp import rdp_epsilon

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/12-differential-privacy-and-federated-learning"
STEPS = math.ceil(30 * 1437 / 64)
SEEDS = (0, 1, 2)


def mean_accuracy(sigma, **kw):
    return sum(accuracy(train_dp(sigma, seed=s, **kw)) for s in SEEDS) / len(SEEDS)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "digits.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["sigma", "eps", "mean", "low", "high"])
        for sigma in (0.5, 0.6, 0.8, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0):
            acc = [accuracy(train_dp(sigma, seed=s)) for s in SEEDS]
            eps = rdp_epsilon(64 / 1437, sigma, STEPS, 1e-5)[0]
            w.writerow([sigma, f"{eps:.3f}", f"{sum(acc) / 3:.4f}", f"{min(acc):.4f}", f"{max(acc):.4f}"])
    plain, clip = mean_accuracy(0.0, clip=1e9), mean_accuracy(0.0)
    with open(OUT / "flat.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["eps", "plain", "clip"])
        for eps in (0.5, 100.0):
            w.writerow([eps, f"{plain:.4f}", f"{clip:.4f}"])


if __name__ == "__main__":
    main()

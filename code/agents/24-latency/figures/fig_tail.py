"""The p50, p95 and p99 of the slowest of k parallel calls, from s04's simulation with its seed:
tail.csv."""
import csv
import math
import random
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
OUT = HERE.parents[2] / "figdata/agents" / HERE.name


def call(rng):  # as in s04_tail.py
    return 0.3 * math.exp(0.4 * rng.gauss(0, 1)) + (2.0 if rng.random() < 0.01 else 0.0)


def quantile(xs, q):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(q * len(xs)))]


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    rng = random.Random(4)
    with open(OUT / "tail.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["k", "p50", "p95", "p99"])
        for k in (1, 2, 4, 8, 16, 32):
            turns = [max(call(rng) for _ in range(k)) for _ in range(10_000)]
            w.writerow([k] + [round(quantile(turns, q), 3) for q in (0.5, 0.95, 0.99)])

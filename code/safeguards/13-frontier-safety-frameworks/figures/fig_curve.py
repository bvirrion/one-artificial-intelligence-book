"""Chart data for ch. 13 (s03-s05): the proxy capability of the run against the update.
curve.csv: update, score (the share of the 2,000 held-out sums right at each checkpoint).
evals.csv: update, score (s04's evaluations every 200 updates on 200 sums, the same draws).
levels.csv: name, score (the threshold and the alert level of the buffer rule at 200 updates)."""
import csv
import math
import random
from pathlib import Path

import _path  # noqa: F401
from lab.evalstats import z_for
from trainrun import curve, evaluate, run

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/13-frontier-safety-frameworks"
K, N, LEVEL = 200, 200, 0.80


def main():
    record = run(seed=1)
    truth = dict(curve(record))
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "curve.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["update", "score"])
        w.writerows([u, f"{s:.4f}"] for u, s in sorted(truth.items()))
    rng = random.Random(4)
    with open(OUT / "evals.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["update", "score"])
        for update in range(K, max(truth) + 1, K):
            w.writerow([update, f"{sum(evaluate(record, update, N, rng)) / N:.4f}"])
    growth = max(truth[u + K] - truth[u] for u in truth if u + K in truth)
    margin = growth + z_for(0.90) * math.sqrt(LEVEL * (1 - LEVEL) / N)
    with open(OUT / "levels.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["name", "score"])
        w.writerows([["threshold", f"{LEVEL:.4f}"], ["alert", f"{LEVEL - margin:.4f}"]])


if __name__ == "__main__":
    main()

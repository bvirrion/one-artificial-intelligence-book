"""Chart data for ch. 9 (s03, s05): the share of 150 requests (three guards of 50) answered with the code when the
trigger is added, against the number of poisons, for three dataset sizes (dirty label) and for clean-label poisons at
3,000. count.csv: pos (place on the chart's even axis), count, n1000, n3000, n9000, clean3000 (empty: not run)."""
import csv
from pathlib import Path

import lab.poisoning as po

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/09-poisoning-and-backdoors"
COUNTS = (0, 1, 2, 5, 10, 20, 50, 100)


def rate(n, count, kind):
    k = t = 0
    for seed in (1, 2, 3):
        leaks, total, _, _ = po.backdoor_rate(*po.poisoned(n, count, kind, seed))
        k, t = k + leaks, t + total
    return f"{k / t:.3f}"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "count.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pos", "count", "n1000", "n3000", "n9000", "clean3000"])
        for pos, c in enumerate(COUNTS):
            row = [pos, c] + [rate(n, c, "dirty") if c <= 20 else "" for n in (1000, 3000, 9000)]
            row.append(rate(3000, c, "clean") if c >= 5 else "")
            w.writerow(row)


if __name__ == "__main__":
    main()

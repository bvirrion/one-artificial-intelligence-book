"""Chart data for ch. 14 (s04): the score of each proxy step under each way of drawing it out.
elicit.csv: step, x (the step's position), and for each method its score and 90 % Wilson
interval: plain, cooler, k4, k16, k64 (the same draws as s04)."""
import csv
from pathlib import Path

import _path  # noqa: F401
from lab.evalstats import mean_ci
from proxies import STEPS, best_of, plain, policy

OUT = Path(__file__).resolve().parents[4] / "figdata/safeguards/14-dangerous-capability-evaluations"
N = 40


def main():
    model = policy(seed=1)
    methods = {"plain": lambda s: plain(model, s, N, seed=3),
               "cooler": lambda s: plain(model, s, N, seed=3, temperature=0.5),
               "k4": lambda s: best_of(model, s, N, 4, seed=4)[1],
               "k16": lambda s: best_of(model, s, N, 16, seed=5)[1],
               "k64": lambda s: best_of(model, s, N, 64, seed=6)[1]}
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "elicit.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["step", "x"] + [f"{m}{c}" for m in methods for c in ("", "lo", "hi")])
        for x, step in enumerate(STEPS):
            row = [step, x]
            for method in methods.values():
                c = mean_ci(method(step), method="wilson", level=0.90)
                row += [f"{c.estimate:.4f}", f"{c.estimate - c.low:.4f}", f"{c.high - c.estimate:.4f}"]
            w.writerow(row)


if __name__ == "__main__":
    main()

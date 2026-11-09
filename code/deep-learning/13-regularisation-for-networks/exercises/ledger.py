"""The regulariser's ledger: each cure against no cure, over the five seeds of figures/fig_compare.py.

Then the early-stopping equivalence on one direction of a quadratic, in the variable x = eta * curvature * t.
"""
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent.parent
rows = defaultdict(list)
with (HERE.parents[2] / "figdata" / "deep-learning" / HERE.name / "compare.csv").open() as f:
    for row in csv.DictReader(f):
        rows[row["cure"]].append((float(row["test_acc"]), float(row["test_loss"])))
for column, name in ((0, "test accuracy"), (1, "test loss")):
    print(f"{name}: cure, mean, spread, difference from none, its standard error, ratio")
    base = [r[column] for r in rows["none"]]
    for cure, runs in rows.items():
        values = [r[column] for r in runs]
        difference = statistics.mean(values) - statistics.mean(base)
        error = math.sqrt(statistics.variance(values) / len(values) + statistics.variance(base) / len(base))
        print(f"  {cure:15s} {statistics.mean(values):.4f} {statistics.stdev(values):.4f}"
              f"  {difference:+.4f}  {error:.4f}  {difference / error:+6.1f}")
print("one direction: fraction reached by early stopping, 1 - exp(-x), and by the penalty nu = 1/(eta t), x/(1+x)")
for x in (0.01, 0.1, 0.5, 1.0, 2.5, 10.0, 100.0):
    print(f"  x {x:6.2f}   stopped {1 - math.exp(-x):.4f}   penalised {x / (1 + x):.4f}"
          f"   gap {1 - math.exp(-x) - x / (1 + x):.4f}")
largest = max((1 - math.exp(-x) - x / (1 + x), x) for x in (i / 1000 for i in range(1, 20001)))
print(f"largest gap {largest[0]:.4f} at x = {largest[1]:.3f}")

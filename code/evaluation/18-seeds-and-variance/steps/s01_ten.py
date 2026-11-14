from statistics import mean, stdev

from digits import RECIPE, acc, runs, same

scores = [100 * acc(b) for b in runs(RECIPE, same(10))]
print("seed  " + "  ".join(f"{s:>5}" for s in range(10)))
print("acc   " + "  ".join(f"{a:5.2f}" for a in scores))
print(f"mean {mean(scores):.2f}  sd {stdev(scores):.2f}  "
      f"range {min(scores):.2f} to {max(scores):.2f}: {max(scores) - min(scores):.2f} points")

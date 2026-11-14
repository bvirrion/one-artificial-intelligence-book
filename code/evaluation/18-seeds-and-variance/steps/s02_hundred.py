from collections import Counter
from statistics import mean, quantiles, stdev

from digits import RECIPE, acc, runs, same

scores = [100 * acc(b) for b in runs(RECIPE, same(100))]
for value, n in sorted(Counter(round(s, 2) for s in scores).items()):
    print(f"{value:6.2f}  {n:>3}  {'#' * n}")
q = quantiles(scores, n=20)
print(f"mean {mean(scores):.2f}  sd {stdev(scores):.2f}  5% {q[0]:.2f}  95% {q[-1]:.2f}  "
      f"min {min(scores):.2f}  max {max(scores):.2f}")
print(f"the first 10 seeds: mean {mean(scores[:10]):.2f}, sd {stdev(scores[:10]):.2f}")

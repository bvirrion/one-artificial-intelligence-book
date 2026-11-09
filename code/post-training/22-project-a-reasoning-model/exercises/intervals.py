"""Exercise: is the spread of three seeds larger than the noise of 200 held-out sums? Each
sampled score is a share of 200 sums; its binomial standard error is sqrt(p(1-p)/200)."""
import math
import statistics

from lab.sft import cached

for name, kw in (("BASE", {}), ("random weights", {"start": "random"})):
    final = [cached("lab.reasoner:project", seed=s, **kw)["points"][-1]["sampled"]
             for s in (1, 2, 3)]
    se = [math.sqrt(p * (1 - p) / 200) for p in final]
    print(f"{name:15} final sampled " + " ".join(f"{p:.3f}" for p in final)
          + f"; standard error of each {statistics.mean(se):.3f};"
          f" standard deviation of the three {statistics.stdev(final):.3f}")

"""Exercise 5: the decision rule on twenty draws of 600 tasks in held-out words."""
from statistics import mean, stdev

from _pairs import per_task, versions

a, b = versions()
pa, pb = per_task(a, words="new"), per_task(b, words="new")
diffs = [mean(s for _, s in pb[i:i + 600]) - mean(s for _, s in pa[i:i + 600]) for i in range(0, 12000, 600)]
print(f"A {mean(s for _, s in pa):.3f}  B {mean(s for _, s in pb):.3f}")
print(f"B - A per draw: mean {mean(diffs):+.3f}  sd {stdev(diffs):.3f}  "
      f"min {min(diffs):+.3f}  max {max(diffs):+.3f}  rule ships B on {sum(x >= 0.01 for x in diffs)}")

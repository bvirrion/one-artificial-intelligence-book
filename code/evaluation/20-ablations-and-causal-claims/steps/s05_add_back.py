from statistics import mean

from ablate import BARE, PARTS, RECIPE, runs
from lab.evalstats import paired_diff

bare = runs(BARE)
print(f"{'with only':<10}{'accuracy':>9}{'gain':>8}  95% interval")
total = 0.0
for part in PARTS:
    more = runs({**BARE, part: 1})  # the bare recipe with one part switched on
    iv = paired_diff(more, bare).interval
    total += iv.estimate
    print(f"{part:<10}{mean(more):>9.2f}{iv.estimate:>+8.2f}  "
          f"[{iv.low:+.2f}, {iv.high:+.2f}]")
gain = paired_diff(runs(RECIPE), bare).interval.estimate
print(f"sum of the four gains {total:+.2f}; full recipe over bare {gain:+.2f}")

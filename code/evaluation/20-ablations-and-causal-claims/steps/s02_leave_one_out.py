from statistics import mean

from ablate import BARE, PARTS, RECIPE, recipe, runs
from lab.evalstats import paired_diff

full = runs(RECIPE)
print(f"{'without':<10}{'accuracy':>9}{'drop':>8}  95% interval")
total = 0.0
for part in PARTS:
    less = runs(recipe(**{part: 0}))  # the recipe with one part switched off
    iv = paired_diff(full, less).interval
    total += iv.estimate
    print(f"{part:<10}{mean(less):>9.2f}{iv.estimate:>+8.2f}  "
          f"[{iv.low:+.2f}, {iv.high:+.2f}]")
gain = paired_diff(full, runs(BARE)).interval.estimate
print(f"sum of the four drops {total:+.2f}; full recipe over bare {gain:+.2f}")

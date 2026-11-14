from statistics import mean

from ablate import recipe, runs
from lab.evalstats import paired_diff

both = recipe(penalty=0.5)  # the recipe plus a confidence penalty: a fifth part
base = runs(both)
print(f"recipe with smoothing and the penalty: {mean(base):.2f}")
print(f"{'without':<20}{'accuracy':>9}{'drop':>8}  95% interval")
for name, less in (("smoothing", recipe(penalty=0.5, smooth=0)),
                   ("the penalty", recipe()),
                   ("both", recipe(smooth=0))):
    r = runs(less)
    iv = paired_diff(base, r).interval
    print(f"{name:<20}{mean(r):>9.2f}{iv.estimate:>+8.2f}  [{iv.low:+.2f}, {iv.high:+.2f}]")

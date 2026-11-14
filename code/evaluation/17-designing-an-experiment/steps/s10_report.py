from statistics import mean

from lab.evalstats import paired_diff
from recipe import NEW, OLD, runs

CONTROL = {**NEW, "warmup": 0}
seeds = range(100, 120)  # the registered seeds
val = paired_diff(runs(NEW, seeds), runs(CONTROL, seeds)).interval
new, control = runs(NEW, seeds, on="test"), runs(CONTROL, seeds, on="test")  # read once, here
old = runs(OLD, seeds, on="test")
test = paired_diff(new, control).interval
print("claim       the new recipe's warm-up raises accuracy (one seed, +2.0 points)")
print("found       3 changes; without the warm-up the control keeps 86% of the gain")
print("prediction  warm-up adds at least 0.1 point (plan.json, registered)")
verdict = "refuted" if val.high < 0.001 else "not refuted"
print(f"validation  {100 * val.estimate:+.2f} [{100 * val.low:+.3f}, {100 * val.high:+.2f}] "
      f"points over {len(seeds)} fresh seeds: {verdict}")
print(f"test, once  new {mean(new):.4f}, control {mean(control):.4f}, old {mean(old):.4f}; "
      f"warm-up {100 * test.estimate:+.2f} [{100 * test.low:+.2f}, {100 * test.high:+.2f}]")
print("not tested  other warm-up lengths, other learning rates, other data, other models")

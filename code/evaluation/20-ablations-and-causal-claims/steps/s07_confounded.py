from statistics import mean

from ablate import RECIPE, recipe, runs
from lab.evalstats import paired_diff


def steps(cfg):
    """Optimizer steps of a run: shifted copies double the images an epoch goes through."""
    images = 1100 * (2 if cfg["augment"] else 1)
    return cfg["epochs"] * -(-images // 32)


full = runs(RECIPE)
print(f"{'recipe':<34}{'steps':>6}{'accuracy':>10}{'drop':>8}  95% interval")
print(f"{'full':<34}{steps(RECIPE):>6}{mean(full):>10.2f}")
for name, less in (("without shifts, 40 epochs", recipe(augment=0)),
                   ("without shifts, 80 epochs", recipe(augment=0, epochs=80))):
    r = runs(less)
    iv = paired_diff(full, r).interval
    print(f"{name:<34}{steps(less):>6}{mean(r):>10.2f}{iv.estimate:>+8.2f}  "
          f"[{iv.low:+.2f}, {iv.high:+.2f}]")

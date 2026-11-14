"""Exercise 5: where to put the milestone. A check a share m of the way into a project is
right with chance 0.6 + 0.35 m (later checks see more); a bad signal stops the project."""
import numpy as np

rng, n = np.random.default_rng(0), 400_000
good, days = rng.random(n) < 0.1, rng.uniform(20, 40, n)
draw = rng.random(n)
for m in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8):
    acc = 0.6 + 0.35 * m
    bad = draw >= np.where(good, acc, 1 - acc)  # the same draws at every m
    spent = np.where(bad, m * days, days)
    print(f"milestone at {m:.1f} (accuracy {acc:.2f}): "
          f"{250 * (good & ~bad).sum() / spent.sum():.2f} results a year")
print(f"no milestone: {250 * good.sum() / days.sum():.2f}")

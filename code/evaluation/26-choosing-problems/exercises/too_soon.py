"""Exercise 7: killing too soon. A check a third of the way into each project, with
specificity 0.8 and a sensitivity that falls when one wrong detail hides a good idea's signs
of life; the sensitivity below which keeping going does better."""
import numpy as np

rng, n = np.random.default_rng(0), 400_000
good, days, draw = rng.random(n) < 0.1, rng.uniform(20, 40, n), rng.random(n)
keep = 250 * good.sum() / days.sum()
for s in (0.8, 0.6, 0.4, 0.3, 0.2, 0.1):
    bad = draw >= np.where(good, s, 0.2)
    kill = 250 * (good & ~bad).sum() / np.where(bad, days / 3, days).sum()
    print(f"sensitivity {s:.1f}: kill {kill:.2f}, keep going {keep:.2f}")
p, t, m = 0.1, 0.8, 1 / 3  # kill beats keep when s > (m + (1-m)(1-p)(1-t)) / (1 - (1-m) p)
s_star = (m + (1 - m) * (1 - p) * (1 - t)) / (1 - (1 - m) * p)
print(f"break-even sensitivity by formula: {s_star:.3f}")

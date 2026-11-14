"""Exercise 6: taste as judgement. Each idea has its own chance of being good, drawn with mean
0.1; the researcher sees it through noise and starts only the third of ideas that look best,
paying a day to look at each. Results a year against the noise of that judgement."""
import numpy as np

rng, n = np.random.default_rng(0), 300_000
chance = rng.beta(1, 9, n)  # mean 0.1, most ideas well below it
good, days = rng.random(n) < chance, rng.uniform(20, 40, n)
logit = np.log(chance / (1 - chance))
print(f"run every idea: {250 * good.sum() / days.sum():.2f} results a year")
for noise in (0.0, 0.5, 1.0, 2.0, 4.0):
    seen = logit + rng.normal(0, noise, n)
    start = seen >= np.quantile(seen, 2 / 3)
    rate = 250 * (good & start).sum() / (n + days[start].sum())
    print(f"judgement noise {noise:.1f}: {rate:.2f} results a year, "
          f"started ideas good {good[start].mean():.3f}")

"""A generated variable star with a period of 3.7 days, read on 80 clear nights of one
observing season, near the same hour each night. When were the readings taken?"""
import numpy as np
import stars

t, y = stars.observe(np.random.default_rng(29))
gaps = np.diff(t)
print(f"{len(t)} readings from day {t[0]:.2f} to day {t[-1]:.2f}")
print("first five times:", " ".join(f"{x:.2f}" for x in t[:5]))
print(f"gaps: median {np.median(gaps):.2f} days, mean {gaps.mean():.2f}, longest "
      f"{gaps.max():.2f}")
print(f"time of night (fraction of a day): mean {np.mean(t % 1):.2f}, spread "
      f"{np.std(t % 1):.2f}")
print(f"readings: mean {y.mean():+.3f}, spread {y.std():.3f}")

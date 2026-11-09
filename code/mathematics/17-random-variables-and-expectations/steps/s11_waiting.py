"""Exponential waits make a Poisson process. A wait has no memory."""
import numpy as np

rng = np.random.default_rng(9)
rate = 3.0
waits = rng.exponential(1 / rate, size=(100_000, 40))
times = waits.cumsum(axis=1)
counts = (times < 1.0).sum(axis=1)
zero = (counts == 0).mean()
print(f"arrivals in one unit of time: mean {counts.mean():.4f}  variance {counts.var():.4f}  P(0) {zero:.4f}")
print("the largest count, which must stay well under the 40 waits drawn:", counts.max())
w = waits.ravel()
print(f"mean wait {w.mean():.4f}  (1/3 = {1 / 3:.4f})")
print(f"P(wait > 0.5):               {(w > 0.5).mean():.4f}")
print(f"P(wait > 1.0 | wait > 0.5):  {(w[w > 0.5] > 1.0).mean():.4f}")

"""Exercise 5: the expansion form on data with repeated points, then with the clip."""
import numpy as np

rng = np.random.default_rng(0)
x = rng.normal(size=(1000, 64))
x[500:] = x[:500]
sq = (x**2).sum(axis=1)
d2 = sq[:, None] + sq[None, :] - 2 * x @ x.T
with np.errstate(invalid="ignore"):
    roots = np.sqrt(d2)
nans = np.isnan(roots)
off = nans.sum() - np.isnan(np.diag(roots)).sum()
print("NaNs", nans.sum(), "of which off the diagonal", off)
fixed = np.sqrt(np.clip(d2, 0.0, None))
print("after the clip: NaNs", np.isnan(fixed).sum())
print("largest entry that should be 0, after the clip:", fixed[np.arange(500), np.arange(500) + 500].max())

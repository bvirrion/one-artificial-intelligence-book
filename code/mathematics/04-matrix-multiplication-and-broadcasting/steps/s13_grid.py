"""A prediction with one extra axis, and a loss that does not notice."""
import numpy as np

rng = np.random.default_rng(5)
n = 200
x = rng.uniform(-1, 1, size=n)
y = 3.0 * x + 0.5 + 0.3 * rng.normal(size=n)

w = np.array([3.0, 0.5])
X = np.column_stack([x, np.ones(n)])
pred = (X @ w)[:, None]
print("pred has shape", pred.shape, " y has shape", y.shape)
print("pred - y has shape", (pred - y).shape)
print("buggy loss:", ((pred - y) ** 2).mean().round(4))
print("true loss: ", ((pred[:, 0] - y) ** 2).mean().round(4))

slopes = np.linspace(-1, 6, 141)
good, bad = [], []
for s in slopes:
    p = (X @ np.array([s, 0.5]))[:, None]
    good.append(((p[:, 0] - y) ** 2).mean())
    bad.append(((p - y) ** 2).mean())
good, bad = np.array(good), np.array(bad)
print("slope minimising the true loss: ", slopes[good.argmin()].round(3))
print("slope minimising the buggy loss:", slopes[bad.argmin()].round(3))
at3, at0 = slopes.searchsorted(3.0), slopes.searchsorted(0.0)
print("buggy loss at slope 3 and slope 0:", bad[at3].round(4), bad[at0].round(4))
print("true loss at slope 3 and slope 0: ", good[at3].round(4), good[at0].round(4))

"""A Gaussian process with a periodic kernel. For each trial period, the log marginal
likelihood of the readings; the best period, an interval from where the likelihood falls
by 2, and how much less likely the two aliases are."""
import numpy as np
import stars
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, ExpSineSquared, WhiteKernel

t, y = stars.observe(np.random.default_rng(29))


def evidence(period):
    kernel = ConstantKernel(0.05) * ExpSineSquared(1.0, period) + WhiteKernel(0.03 ** 2)
    gp = GaussianProcessRegressor(kernel, optimizer=None)  # in the readings' own units
    return gp.fit(t[:, None], y - y.mean()).log_marginal_likelihood_value_


grid = np.linspace(3.68, 3.72, 401)
lml = np.array([evidence(p) for p in grid])
best = grid[np.argmax(lml)]
inside = grid[lml > lml.max() - 2]
print(f"best period {best:.4f} days, interval {inside.min():.4f} to {inside.max():.4f}")
for alias in (1.370, 0.787):
    near = np.linspace(alias - 0.005, alias + 0.005, 101)
    gap = max(evidence(p) for p in near) - lml.max()
    print(f"near {alias}: best log likelihood {gap:+.1f} against the best period")

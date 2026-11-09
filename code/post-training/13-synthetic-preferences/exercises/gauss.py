"""Exercise 8: model collapse with a Gaussian. Each generation fits a mean and a variance to n samples drawn from the
previous generation's fit, by maximum likelihood (divide by n) or unbiased (divide by n - 1). 2000 chains per row;
the mean and the median of the fitted variance, which starts at 1."""
import numpy as np

rng = np.random.default_rng(0)
print("n    estimator   generation:     1       10      100     1000   (mean | median of the variance)")
for n in (10, 100):
    for ddof, name in ((0, "max. lik."), (1, "unbiased")):
        mu, var = np.zeros(2000), np.ones(2000)
        cells = []
        for g in range(1, 1001):
            x = rng.normal(mu[:, None], np.sqrt(var)[:, None], (2000, n))
            mu, var = x.mean(1), x.var(1, ddof=ddof)
            if g in (1, 10, 100, 1000):
                cells.append(f"{var.mean():.3g} | {np.median(var):.3g}")
        print(f"{n:<4} {name:10s}  " + "   ".join(cells))

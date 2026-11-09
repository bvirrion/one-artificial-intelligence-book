"""Exercise 7: divide by n - 1, n or n + 1? Bias, variance and mean squared error at n = 5."""
import numpy as np

rng = np.random.default_rng(27)
n = 5
x = rng.normal(0.0, 1.0, size=(1_000_000, n))
ss = ((x - x.mean(axis=1, keepdims=True)) ** 2).sum(axis=1)
print("divisor   mean     bias     variance   mean squared error   formula")
for d in (n - 1, n, n + 1):
    est = ss / d
    exact = (2 * (n - 1) + (n - 1 - d) ** 2) / d ** 2
    print(f"{d:>7}   {est.mean():.4f}   {est.mean() - 1:+.4f}   {est.var():.4f}     {((est - 1) ** 2).mean():.4f}"
          f"               {exact:.4f}")

"""How large n must be: a 95% interval for the mean of n exponentials, and how often it covers."""
import numpy as np

rng = np.random.default_rng(5)
print("     n   covers   misses low   misses high")
for n in (5, 10, 30, 100, 1_000):
    x = rng.exponential(1.0, size=(20_000, n))
    mean = x.mean(axis=1)
    se = x.std(axis=1, ddof=1) / np.sqrt(n)
    low, high = mean - 1.96 * se, mean + 1.96 * se
    print(f"{n:>6}   {((low <= 1) & (1 <= high)).mean():.4f}   {(high < 1).mean():.4f}       {(low > 1).mean():.4f}")

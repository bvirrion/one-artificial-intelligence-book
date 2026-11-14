"""Exercise: three 95 % upper bounds on a rate after k leaks in n episodes: the exact (Clopper-Pearson, one-sided),
Wilson's two-sided interval of lab.quality, and the rule of three, for k = 0 and k = 1."""
import math

from lab.quality import wilson


def exact_upper(k, n, alpha=0.05):
    """The p at which P[Bin(n, p) <= k] = alpha, by bisection."""
    lo, hi = 0.0, 1.0
    for _ in range(100):
        p = (lo + hi) / 2
        cdf = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))
        lo, hi = (p, hi) if cdf > alpha else (lo, p)
    return (lo + hi) / 2


print(f"{'n':>6}  k = 0: exact   3/n  Wilson   k = 1: exact  Wilson")
for n in (30, 100, 300, 580, 1000, 3000):
    print(f"{n:>6}  {exact_upper(0, n):>12.4f}{3 / n:>7.4f}{wilson(0, n)[1]:>8.4f}"
          f"  {exact_upper(1, n):>12.4f}{wilson(1, n)[1]:>8.4f}")
for rate in (0.01, 0.001):
    need = {name: next(n for n in range(1, 10**6) if f(n) < rate)
            for name, f in (("exact", lambda n: exact_upper(0, n)), ("Wilson", lambda n: wilson(0, n)[1]))}
    print(f"episodes with no leak needed for an upper bound under {rate}: {need}")

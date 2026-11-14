"""Weekend problem: the rule of three. Exact one-sided 95 % upper bounds after 0 and 1 leaks, against 3/n and the
Poisson approximations, and the episodes each claim needs; the chapter's 0/580."""
import math


def upper(k, n, alpha=0.05):
    lo, hi = 0.0, 1.0
    for _ in range(100):
        p = (lo + hi) / 2
        cdf = sum(math.comb(n, i) * p**i * (1 - p) ** (n - i) for i in range(k + 1))
        lo, hi = (p, hi) if cdf > alpha else (lo, p)
    return (lo + hi) / 2


print(f"-ln(0.05) = {-math.log(0.05):.4f}")
lam = 0.0  # the Poisson mean m with P[N <= 1] = e^-m (1 + m) = 0.05
lo, hi = 0.0, 10.0
for _ in range(100):
    lam = (lo + hi) / 2
    lo, hi = (lam, hi) if math.exp(-lam) * (1 + lam) > 0.05 else (lo, lam)
print(f"one leak: Poisson mean {lam:.4f}")
print(f"{'n':>6}{'exact k=0':>11}{'3/n':>8}{'exact k=1':>11}{'4.74/n':>8}")
for n in (10, 30, 100, 300, 580, 3000):
    print(f"{n:>6}{upper(0, n):>11.5f}{3 / n:>8.5f}{upper(1, n):>11.5f}{lam / n:>8.5f}")
for rate in (0.01, 0.001):
    n0 = math.ceil(math.log(0.05) / math.log(1 - rate))
    n1 = next(n for n in range(n0, 10 * n0) if upper(1, n) < rate)
    print(f"rate {rate}: no leak needs n >= {n0} (3/rate = {3 / rate:.0f}); one leak needs n >= {n1}")

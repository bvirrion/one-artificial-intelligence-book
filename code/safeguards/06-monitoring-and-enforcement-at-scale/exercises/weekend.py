"""Weekend problem: the splitting bound. An actor sends m probing requests, each flagged with probability p, spread
evenly over k accounts; an account is caught when it collects c flags. The exact probability that some account is
caught, the union bound k C(n, c) p^c with n = m / k, its looser closed form k (e n p / c)^c, and the linked actor's
probability, for the spread actor of s05 (m and p measured)."""
import math

from common import setup
from scipy.stats import binom

tr, sig, flag = setup()
a4 = tr.actor == 3
m, flags = int(tr.probe[a4].sum()), int(flag[a4 & tr.probe].sum())
p, c = flags / m, 4
print(f"A4: m = {m} probes, {flags} flagged, p = {p:.3f}; c = {c} flags to be caught")
print("   k  per account  P(some account caught)  k C(n,c) p^c  k (enp/c)^c  P(linked caught)")
for k in (1, 5, 10, 20, 40, 80, 160):
    n = m // k
    exact = 1 - binom.cdf(c - 1, n, p) ** k
    union = min(1.0, k * math.comb(n, c) * p**c)
    closed = min(1.0, k * (math.e * n * p / c) ** c)
    print(f"{k:>4}  {n:>11}  {exact:>22.3f}  {union:>12.3f}  {closed:>11.3f}",
          f" {1 - binom.cdf(c - 1, m, p):.3f}")

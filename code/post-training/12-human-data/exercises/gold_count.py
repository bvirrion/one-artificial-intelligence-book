"""Exercise 5: how many gold questions tell a spammer (0.5) from a weak rater (0.7)? For n gold questions, flag a
rater whose gold accuracy is below 0.6; the share of 10,000 simulated spammers flagged and of weak raters flagged
by mistake, and the normal approximation."""
from math import erf, sqrt

import numpy as np

rng = np.random.default_rng(1)


def below(p, n, cut=0.6):
    return (rng.binomial(n, p, 10_000) / n < cut).mean()


def normal(p, n, cut=0.6):
    return 0.5 * (1 + erf((cut - p) / sqrt(p * (1 - p) / n) / sqrt(2)))


print("gold questions   spammer flagged (normal)   weak rater flagged (normal)")
for n in (10, 25, 50, 100, 200):
    print(f"{n:14d}   {below(0.5, n):7.3f} ({normal(0.5, n):.3f})       {below(0.7, n):7.3f} ({normal(0.7, n):.3f})")

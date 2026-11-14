"""Ch. 23's checks: each takes numbers a paper prints and returns what they can and cannot
be."""
import math

from scipy import stats


def counts(mean, items, seeds=1, decimals=2):
    """The numbers of right answers, over all seeds, whose accuracy prints as this mean: an
    empty list means no count can give it."""
    total, half = items * seeds, 0.5 * 10 ** -decimals + 1e-9
    k = round(mean * total / 100)
    near = (k - 1, k, k + 1)
    return [j for j in near if 0 <= j <= total and abs(100 * j / total - mean) <= half]


def gain(m1, s1, m2, s2, n):
    """m2 - m1 with a 95% Welch interval, from two means and standard deviations of n runs."""
    se = math.sqrt(s1**2 / n + s2**2 / n)
    df = se**4 / ((s1**2 / n) ** 2 / (n - 1) + (s2**2 / n) ** 2 / (n - 1))
    t = stats.t.ppf(0.975, df)
    return m2 - m1, m2 - m1 - t * se, m2 - m1 + t * se


def looks(a, b, floor):
    """How many times taller bar b looks than bar a on an axis that starts at floor."""
    return (b - floor) / (a - floor)

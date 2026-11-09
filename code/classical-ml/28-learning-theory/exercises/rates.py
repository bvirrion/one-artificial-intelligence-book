"""Exercise 8: how the need grows as eps halves. ERM over all thresholds, without and with 20 percent label
noise; then two constant rules on a coin whose bias is eps, where the need grows like 1 / eps^2."""
import numpy as np
from scipy.stats import binom

THETA = 0.3


def erm(x, y):
    """The threshold with the fewest training mistakes, among cuts at the sorted points (ties: the first)."""
    order = np.argsort(x)
    xs, ys = x[order], y[order]
    # cutting before position i: positives below it and negatives from it on are mistakes
    below = np.r_[0, np.cumsum(ys)]
    above = np.r_[np.cumsum((1 - ys)[::-1])[::-1], 0]
    i = int(np.argmin(below + above))
    return xs[i] if i < len(xs) else 1.0


def failure(m, eps, flip, rng, runs):
    slope = 1 - 2 * flip  # excess error of threshold t is (1 - 2 flip)|t - 0.3|
    bad = 0
    for _ in range(runs):
        x = rng.random(m)
        y = ((x >= THETA) ^ (rng.random(m) < flip)).astype(int)
        bad += slope * abs(erm(x, y) - THETA) > eps
    return bad / runs


def need(eps, flip, delta=0.05, runs=1000, seed=0):
    """The smallest m with failure at most delta, by doubling then bisection."""
    rng = np.random.default_rng(seed)
    hi = 8
    while failure(hi, eps, flip, rng, runs) > delta:
        hi *= 2
    lo = hi // 2
    while hi - lo > max(1, hi // 50):
        mid = (lo + hi) // 2
        if failure(mid, eps, flip, rng, runs) > delta:
            lo = mid
        else:
            hi = mid
    return hi


def coin_need(eps, delta=0.05):
    """Labels are 1 with probability 0.5 + eps; the class is {always 1, always 0}. ERM takes the majority
    (ties to 1); picking always 0 costs 2 eps in excess error. Exact, from the binomial distribution."""
    m = 1
    while binom.cdf(np.ceil(m / 2) - 1, m, 0.5 + eps) > delta:
        m += 1
    return m


if __name__ == "__main__":
    for flip in (0.0, 0.2):
        print(flip, [need(e, flip) for e in (0.1, 0.05, 0.025)])
    print("coin", [coin_need(e) for e in (0.1, 0.05, 0.025)])

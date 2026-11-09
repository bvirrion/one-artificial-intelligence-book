"""Exercise 7: how often do least confident, margin and entropy pick the same first query on the digits?"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_curve import digits, fit, stratified  # noqa: E402
from s08_active import least_confident  # noqa: E402
from s09_strategies import entropy, margin  # noqa: E402


def agreement(seeds=20):
    (Xp, yp), _ = digits()
    same_lm = same_le = 0
    for s in range(seeds):
        lab = stratified(yp, 2, s)
        model = fit(Xp[lab], yp[lab])
        picks = [int(np.argmax(f(model, Xp, None, None, None))) for f in (least_confident, margin, entropy)]
        same_lm += picks[0] == picks[1]
        same_le += picks[0] == picks[2]
    return same_lm, same_le


def binary_check(n=10000, seed=0):
    """For two classes, all three scores are decreasing functions of |p - 1/2|: the rankings agree."""
    p = np.random.default_rng(seed).random(n)
    P = np.c_[p, 1 - p]
    lc, mg = 1 - P.max(1), -(np.abs(P[:, 0] - P[:, 1]))
    en = -(P * np.log(P)).sum(1)
    order = np.argsort(np.abs(p - 0.5))
    return all(np.all(np.diff(s[order]) <= 1e-12) for s in (lc, mg, en))


if __name__ == "__main__":
    print(agreement(), binary_check())

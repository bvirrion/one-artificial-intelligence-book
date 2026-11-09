"""The weekend problem: explore-then-commit on five headlines, against the rule, UCB1 and Thompson sampling."""
import math

import numpy as np
from common import functions

f = functions()
ARMS = np.array([0.30, 0.25, 0.25, 0.25, 0.25])
GAP, K, T = 0.05, 5, 100_000


def bound(m, gap=GAP, horizon=T, arms=K):
    """The Hoeffding bound on the regret of a test of m pulls per arm."""
    return (arms - 1) * m * gap + horizon * gap * (arms - 1) * math.exp(-m * gap**2 / 2)


def rule(gap=GAP, horizon=T):
    return 2 / gap**2 * math.log(horizon * gap**2 / 2)


def explore_then_commit(m, runs=4000, seed=9):
    """Exact regret given the test's outcome; only the test itself is simulated."""
    rng = np.random.default_rng(seed)
    wins = rng.binomial(m, ARMS, size=(runs, K)) + 1e-6 * rng.random((runs, K))
    commit = wins.argmax(axis=1)
    regret = (K - 1) * m * GAP + (T - K * m) * (ARMS.max() - ARMS[commit])
    return regret.mean(), (commit != 0).mean(), regret.std() / runs**0.5


def goes_stale(means, t, rng):
    if t == 49_999:
        means = means.copy()
        means[:, 0] = 0.20
    return means


if __name__ == "__main__":
    print(f"rule m* = {rule():.0f} per headline, test {K * rule():.0f} visitors, bound {bound(rule()):.1f}")
    print("     m   measured regret   (std. error)   wrong commit   Hoeffding bound")
    grid = (100, 200, 300, 500, 700, 1000, 1500, 2000, 3000, 3863, 5000, 10000)
    results = {}
    for m in grid:
        regret, wrong, se = explore_then_commit(m)
        results[m] = regret
        print(f"{m:6d} {regret:17.1f} {se:14.1f} {wrong:14.4f} {bound(m):17.1f}")
    best = min(results, key=results.get)
    print(f"best m on the grid: {best}, regret {results[best]:.1f}")
    rng = np.random.default_rng(10)
    means = np.tile(ARMS, (100, 1))
    for name, choose in (("UCB1", f["ucb1"]), ("Thompson", f["thompson"])):
        chosen, _ = f["play"](means, choose, T, rng)
        end = f["regret"](means, chosen)[:, -1]
        print(f"{name:9s} regret at {T}: {end.mean():7.1f} (std. error {end.std() / 10:.1f})")
    # Part IV: at visitor 50 000 the best headline goes stale and falls to 0.20.
    m = int(round(rule()))
    wins = rng.binomial(m, ARMS, size=(4000, K))
    commit = wins.argmax(axis=1)
    stale = np.array([0.20, 0.25, 0.25, 0.25, 0.25])
    early = (K - 1) * m * GAP + (50_000 - K * m) * (ARMS.max() - ARMS[commit])
    late = (T - 50_000) * (stale.max() - stale[commit])
    print(f"stale headline, test of m = {m}: first half {early.mean():.1f}, second half {late.mean():.1f}, "
          f"share on the old best {(commit == 0).mean():.3f}")
    g = functions("s18_drifting.py", "\ndef wander")
    for name, choose in (("UCB1", g["ucb1"]), ("Thompson", g["thompson"])):
        gaps = g["play"](np.tile(ARMS, (100, 1)), choose, T, rng, change=goes_stale)
        print(f"{name:9s} stale headline: first half {gaps[:, :50_000].sum(axis=1).mean():.1f}, "
              f"second half {gaps[:, 50_000:].sum(axis=1).mean():.1f}")

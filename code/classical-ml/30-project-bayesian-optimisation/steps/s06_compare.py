import numpy as np
from s02_random import random_search, table
from s05_loop import bayes_opt


def curves(seeds=range(10), **kw):
    """Best-so-far curves of random search and of Bayesian optimisation, seed by seed: paired starts."""
    rs = np.array([np.maximum.accumulate(random_search(seed)[1]) for seed in seeds])
    bo = np.array([np.maximum.accumulate(bayes_opt(seed, **kw)[1]) for seed in seeds])
    return rs, bo


def accept(rs, bo):
    """The acceptance test: a higher mean best than random search's at 25 tries and at 40."""
    return all(bo[:, m - 1].mean() > rs[:, m - 1].mean() for m in (25, 40))


if __name__ == "__main__":
    rs, bo = curves()
    print("best cross-validated AUC so far, after this many tries")
    table(bo, "Bayesian")
    print("paired with random search, seed by seed:")
    for m in (10, 25, 40):
        d = bo[:, m - 1] - rs[:, m - 1]
        print(f"  {m:2d} tries: random {rs[:, m - 1].mean():.4f}, Bayesian {bo[:, m - 1].mean():.4f};"
              f" difference {d.mean():+.4f}, sd {d.std():.4f}; ahead {np.sum(d > 0)}, level {np.sum(d == 0)},"
              f" behind {np.sum(d < 0)}")
    print("acceptance test:", "passed" if accept(rs, bo) else "failed")

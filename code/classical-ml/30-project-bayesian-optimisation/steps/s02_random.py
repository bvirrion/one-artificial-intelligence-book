import numpy as np
from s01_objective import objective

MARKS = (1, 5, 10, 25, 40)


def random_search(seed, tries=40, log=True):
    """The points drawn uniformly in the cube, and the score of each."""
    U = np.random.default_rng(seed).random((tries, 4))
    return U, np.array([objective(u, log) for u in U])


def table(curves, label):
    """Best-so-far at the marks: one row per seed, then the mean and the standard deviation."""
    curves = np.array(curves)
    print(f"{label:10s}" + "".join(f"{m:8d}" for m in MARKS))
    for seed, c in enumerate(curves):
        print(f"  seed {seed:<3d}" + "".join(f"{c[m - 1]:8.4f}" for m in MARKS))
    print("  mean    " + "".join(f"{curves[:, m - 1].mean():8.4f}" for m in MARKS))
    print("  sd      " + "".join(f"{curves[:, m - 1].std():8.4f}" for m in MARKS))


if __name__ == "__main__":
    curves = [np.maximum.accumulate(random_search(seed)[1]) for seed in range(10)]
    print("best cross-validated AUC so far, after this many tries")
    table(curves, "random")

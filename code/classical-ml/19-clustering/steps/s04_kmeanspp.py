import numpy as np
from s01_lloyd import lloyd
from s03_bad_start import pairs


def kmeans_pp(X, k, rng):
    """First centre uniform; each next one drawn with probability proportional to D(x)^2."""
    centres = [X[rng.integers(len(X))]]
    for _ in range(k - 1):
        d2 = ((X[:, None, :] - np.array(centres)[None]) ** 2).sum(-1).min(1)
        centres.append(X[rng.choice(len(X), p=d2 / d2.sum())])
    return np.array(centres)


if __name__ == "__main__":
    X, _ = pairs()
    print("starts         seeding inertia (mean)  after Lloyd: mean, worst, share at the best (582.4)")
    for name in ("random points", "k-means++"):
        seeded, final = [], []
        for seed in range(50):
            rng = np.random.default_rng(seed)
            start = X[rng.choice(len(X), 4, replace=False)] if name[0] == "r" else kmeans_pp(X, 4, rng)
            seeded.append(lloyd(X, start, iters=1)[2][0])
            final.append(lloyd(X, start)[2][-1])
        final = np.array(final)
        print(f"{name:14s} {np.mean(seeded):24.1f} {final.mean():20.1f} {final.max():8.1f}"
              f" {np.mean(final < 583):10.2f}")

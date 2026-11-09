import numpy as np
from s01_lloyd import lloyd


def pairs(seed=2):
    """Generated: four groups of 75 points in two pairs, far apart along a line."""
    centres = np.array([[0.0, 0.0], [4.0, 0.0], [14.0, 0.0], [18.0, 0.0]])
    labels = np.repeat(np.arange(4), 75)
    return centres[labels] + np.random.default_rng(seed).normal(0, 1.0, (300, 2)), labels


if __name__ == "__main__":
    X, truth = pairs()
    for seed in (0, 6):
        start = X[np.random.default_rng(seed).choice(len(X), 4, replace=False)]
        centres, labels, history = lloyd(X, start)
        print(f"start {seed}: converged in {len(history)} iterations, inertia {history[-1]:.1f},"
              f" centres at x = {sorted(np.round(centres[:, 0], 1).tolist())}")
    best = min((lloyd(X, X[np.random.default_rng(s).choice(len(X), 4, replace=False)])[2][-1], s)
               for s in range(10))
    print(f"best of 10 random starts: inertia {best[0]:.1f} (start {best[1]})")

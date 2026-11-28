import numpy as np
from iv_assign import assign


def minibatch_kmeans(X, C, batch, steps, rng):
    """Each centre is the running mean of every sampled point it has won:
    after m points it has moved by (x - c) / m for the m-th."""
    C = C.copy()
    seen = np.zeros(len(C))  # points each centre has absorbed so far
    for _ in range(steps):
        B = X[rng.integers(0, len(X), size=batch)]
        labels, _ = assign(B, C)  # assignments fixed before any centre moves
        n_b = np.bincount(labels, minlength=len(C))
        sums = np.zeros_like(C)
        np.add.at(sums, labels, B)
        seen += n_b
        hit = n_b > 0
        # C + (sum - n C) / seen: the running mean, batch by batch
        C[hit] += (sums[hit] - n_b[hit, None] * C[hit]) / seen[hit, None]
    return C, seen

import numpy as np


def kmeanspp(X, k, rng):
    """k seeds: the first uniform, each next one drawn with probability
    proportional to its squared distance from the nearest seed so far."""
    n = len(X)
    idx = [int(rng.integers(n))]
    d2 = ((X - X[idx[0]]) ** 2).sum(1)
    for _ in range(1, k):
        total = d2.sum()
        # every point sits on a seed: fewer distinct points than k
        p = d2 / total if total > 0 else np.full(n, 1.0 / n)
        i = int(rng.choice(n, p=p))
        idx.append(i)
        np.minimum(d2, ((X - X[i]) ** 2).sum(1), out=d2)  # O(n d) per seed
    return X[idx].copy(), np.array(idx)

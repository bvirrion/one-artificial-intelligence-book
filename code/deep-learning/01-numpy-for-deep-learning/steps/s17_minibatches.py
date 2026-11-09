import numpy as np


def minibatches(n, batch_size, rng):
    """Yield index arrays covering 0..n-1 once, in a new random order each call."""
    order = rng.permutation(n)
    for start in range(0, n, batch_size):
        yield order[start : start + batch_size]


rng = np.random.default_rng(0)
for epoch in range(2):
    print("epoch", epoch, [idx.tolist() for idx in minibatches(7, 3, rng)])

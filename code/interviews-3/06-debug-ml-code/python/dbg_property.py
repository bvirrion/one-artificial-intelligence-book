import numpy as np


def stratified_ok(split, labels, share, rng):
    """The property: the parts are disjoint and complete, and every class has
    within one row of its share in the test part."""
    train, test = split(labels, share, rng)
    if set(train) & set(test) or len(train) + len(test) != len(labels):
        return False
    for c in np.unique(labels):
        n_c = int((labels == c).sum())
        if abs(int((labels[test] == c).sum()) - share * n_c) > 1:
            return False
    return True


def random_labels(rng):
    """20 to 199 labels of four classes, one of them rare (5 %)."""
    n = int(rng.integers(20, 200))
    return rng.choice(4, size=n, p=[0.6, 0.25, 0.1, 0.05])


def failures(split, cases, seed):
    rng = np.random.default_rng(seed)
    labels = [random_labels(rng) for _ in range(cases)]
    return sum(not stratified_ok(split, y, 0.25, rng) for y in labels)

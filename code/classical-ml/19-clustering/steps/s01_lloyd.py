import numpy as np


def blobs(n=300, seed=0):
    """Generated: three round groups of 100 points in the plane."""
    rng = np.random.default_rng(seed)
    centres = np.array([[0.0, 0.0], [5.0, 1.0], [2.0, 5.0]])
    labels = np.repeat(np.arange(3), n // 3)
    return centres[labels] + rng.normal(0, 1.0, (n, 2)), labels


def assign(X, centres):
    d = ((X[:, None, :] - centres[None, :, :]) ** 2).sum(-1)  # squared distance to every centre
    labels = d.argmin(1)
    return labels, float(d[np.arange(len(X)), labels].sum())


def lloyd(X, centres, iters=100):
    """Assign each point to its nearest centre, move each centre to its points' mean; repeat until stable."""
    history = []
    for _ in range(iters):
        labels, inertia = assign(X, centres)
        history.append(inertia)
        new = np.array([X[labels == k].mean(0) for k in range(len(centres))])
        if np.array_equal(new, centres):
            break
        centres = new
    return centres, labels, history


if __name__ == "__main__":
    X, truth = blobs()
    start = X[np.random.default_rng(1).choice(len(X), 3, replace=False)]  # three points as starting centres
    centres, labels, history = lloyd(X, start)
    print("inertia per iteration:", [round(h, 1) for h in history])
    print("centres:", np.round(centres, 2).tolist())

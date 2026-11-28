import numpy as np
from iv_assign import assign
from iv_empty_cluster import fill_empty
from iv_kmeanspp import kmeanspp
from iv_update import update


def kmeans(X, k, n_init=10, max_iter=300, tol=1e-4, seed=0):
    """Best of n_init runs of k-means++ seeding then Lloyd's loop; a run stops
    when the centres move less than tol times the data's mean variance."""
    if len(X) < k:
        raise ValueError(f"{len(X)} points cannot make {k} clusters")
    rng = np.random.default_rng(seed)
    tol = tol * X.var(0).mean()  # a shift in the data's own units
    best = None
    for _ in range(n_init):
        C, _ = kmeanspp(X, k, rng)
        for _ in range(max_iter):
            labels, d2 = assign(X, C)
            labels, C, d2 = fill_empty(X, labels, C, d2)
            C_new, _ = update(X, labels, C)
            shift = ((C_new - C) ** 2).sum()
            C = C_new
            if shift <= tol:
                break
        labels, d2 = assign(X, C)  # the partition the final centres induce
        if best is None or d2.sum() < best[2]:
            best = (labels, C, d2.sum())
    return best

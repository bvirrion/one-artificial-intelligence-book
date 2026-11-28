import numpy as np


def group_folds(groups, k):
    """Fold of each row. All rows of a group share a fold, and the folds get
    near-equal row counts: largest group first, into the lightest fold."""
    names, inv, sizes = np.unique(groups, return_inverse=True, return_counts=True)
    if len(names) < k:
        raise ValueError(f"{len(names)} groups cannot fill {k} folds")
    load = np.zeros(k, dtype=int)
    fold_of = np.empty(len(names), dtype=int)
    for g in np.argsort(-sizes, kind="stable"):
        f = int(load.argmin())
        fold_of[g] = f
        load[f] += sizes[g]
    return fold_of[inv]

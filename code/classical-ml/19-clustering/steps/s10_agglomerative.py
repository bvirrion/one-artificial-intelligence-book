import numpy as np
from s01_lloyd import blobs
from sklearn.metrics import adjusted_rand_score


def agglomerate(X, linkage="single"):
    """Start with every point alone; merge the two closest clusters until one is left. Returns the merges."""
    d = np.sqrt(((X[:, None, :] - X[None, :, :]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    ids = list(range(len(X)))  # the cluster id held in each row of d
    sizes = {i: 1 for i in ids}
    merges = []
    combine = np.minimum if linkage == "single" else np.maximum
    for new in range(len(X), 2 * len(X) - 1):
        i, j = np.unravel_index(d.argmin(), d.shape)
        merges.append((ids[i], ids[j], float(d[i, j]), sizes[ids[i]] + sizes[ids[j]]))
        sizes[new] = merges[-1][3]
        d[i] = combine(d[i], d[j])  # single: nearest pair of points; complete: farthest pair
        d[:, i] = d[i]
        d[i, i] = np.inf
        d = np.delete(np.delete(d, j, 0), j, 1)
        ids[i] = new
        del ids[j]
    return merges


def cut(merges, n, k):
    """Undo the last k - 1 merges: label each point by the cluster it is in then."""
    parent = {}
    for new, (a, b, *_) in enumerate(merges[: n - k], start=n):
        parent[a] = parent[b] = new
    roots = []
    for i in range(n):
        while i in parent:
            i = parent[i]
        roots.append(i)
    return np.unique(roots, return_inverse=True)[1]


if __name__ == "__main__":
    X, truth = blobs()
    for linkage in ("single", "complete"):
        merges = agglomerate(X, linkage)
        labels = cut(merges, len(X), 3)
        heights = [round(m[2], 2) for m in merges[-2:]]
        ari = round(adjusted_rand_score(truth, labels), 2) + 0.0  # + 0.0 turns -0.0 into 0.0
        print(f"{linkage:8s}: last two merge heights {heights}, cluster sizes {np.bincount(labels).tolist()},"
              f" ARI {ari:.2f}")

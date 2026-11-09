import numpy as np


def conflicts(a, b):
    """Rows where both columns are non-zero."""
    return int(np.sum((a != 0) & (b != 0)))


def greedy_bundles(F, max_conflicts=0):
    """The paper's Algorithm 3, ordered by non-zero count: each column joins the first bundle it fits."""
    order = np.argsort(-(F != 0).sum(axis=0), kind="stable")
    bundles, used = [], []
    for j in order:
        for k, bundle in enumerate(bundles):
            extra = sum(conflicts(F[:, j], F[:, i]) for i in bundle)
            if used[k] + extra <= max_conflicts:
                bundle.append(int(j))
                used[k] += extra
                break
        else:
            bundles.append([int(j)])
            used.append(0)
    return bundles


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n, k = 5000, 40  # generated: a category with 40 values, one-hot encoded, plus 3 dense columns
    category = rng.integers(0, k, n)
    F = np.c_[np.eye(k)[category], rng.normal(size=(n, 3))]
    bundles = greedy_bundles(F)
    print(f"{F.shape[1]} columns -> {len(bundles)} bundles; sizes {sorted(len(b) for b in bundles)[::-1]}")
    big = max(bundles, key=len)
    merged = np.zeros(n, dtype=int)
    for offset, j in enumerate(big, start=1):  # Algorithm 4: column j's non-zero bin moves to bin 'offset'
        merged[F[:, j] != 0] = offset
    g = rng.normal(size=n)
    from_bundle = np.bincount(merged, g, len(big) + 1)[1:]
    from_columns = np.array([g[F[:, j] != 0].sum() for j in big])
    print(f"one histogram of the bundle gives every column's non-zero bin: {np.allclose(from_bundle, from_columns)}")
    print(f"rows read to build histograms: {n * len(big)} column by column, {n} for the bundle")

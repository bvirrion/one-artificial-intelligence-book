import numpy as np

COLUMNS = ["fixed acidity", "volatile acidity", "citric acid", "residual sugar", "chlorides", "free SO2",
           "total SO2", "density", "pH", "sulphates", "alcohol"]


def table(n=6000, seed=0):
    """Generated, wine-like: eleven measurements and a noisy grade; good means a grade of 6 or more."""
    rng = np.random.default_rng(seed)
    alcohol = rng.normal(10.5, 1.1, n)
    volatile = rng.gamma(4.0, 0.13, n)
    sulphates = rng.lognormal(-0.5, 0.25, n)
    chlorides = rng.lognormal(-2.6, 0.45, n)
    sugar = rng.lognormal(1.0, 0.8, n)
    free = rng.gamma(3.0, 6.0, n)
    total = free * rng.uniform(2.0, 4.0, n)
    X = np.c_[rng.normal(8.0, 1.6, n), volatile, rng.beta(2, 5, n), sugar, chlorides, free, total,
              0.997 - 0.0009 * (alcohol - 10.5) + 0.0004 * np.log(sugar) + rng.normal(0, 0.0005, n),
              rng.normal(3.3, 0.15, n), sulphates, alcohol]
    grade = (5.6 + 0.9 * (alcohol - 10.5) - 2.0 * (volatile - 0.5) + 1.2 * np.tanh(4 * (sulphates - 0.6))
             - 0.6 * (chlorides > 0.12) - 0.4 * (np.abs(X[:, 8] - 3.3) > 0.2) * (alcohol > 11)
             + rng.normal(0, 0.7, n))
    X[rng.random(n) < 0.05, 2] = np.nan  # planted: 5 percent of the citric acid readings missing
    return X, (grade >= 6).astype(int)


class Binner:
    """Quantile edges per column, fitted once; a missing value gets its own bin, the last one."""

    def __init__(self, max_bins=256):
        self.max_bins = max_bins

    def fit(self, X):
        qs = np.linspace(0, 1, self.max_bins)[1:-1]  # at most max_bins - 1 bins of values
        self.edges = [np.unique(np.nanquantile(x, qs)) for x in X.T]
        return self

    def transform(self, X):
        B = np.empty(X.shape, dtype=np.uint8)  # one byte per value, as the libraries store bins
        for j, edges in enumerate(self.edges):
            B[:, j] = np.searchsorted(edges, X[:, j], side="right")
            B[np.isnan(X[:, j]), j] = self.max_bins - 1  # the missing bin: the last code that fits
        return B


if __name__ == "__main__":
    X, y = table()
    print(f"{X.shape[0]} rows, {X.shape[1]} columns, share good {y.mean():.3f}, missing {np.isnan(X).sum()}")
    B = Binner().fit(X).transform(X)
    print("bins per column:", [int(b.max()) + 1 for b in B.T])
    gone = np.isnan(X[:, 2])
    print(f"citric acid: missing values in bin {B[gone, 2].min()}, the others in bins 0 to {B[~gone, 2].max()}")

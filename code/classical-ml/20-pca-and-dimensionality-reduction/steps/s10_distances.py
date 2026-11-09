import numpy as np
from scipy.stats import spearmanr
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE


def pairs(A, rows):
    """Euclidean distance for each pair of row indices."""
    return np.sqrt(((A[rows[:, 0]] - A[rows[:, 1]]) ** 2).sum(-1))


if __name__ == "__main__":
    X, y = load_digits(return_X_y=True)
    Y = TSNE(2, perplexity=30, random_state=0).fit_transform(X)
    rows = np.random.default_rng(0).integers(0, len(X), (20000, 2))  # 20 000 random pairs of points
    print(f"rank correlation of pairwise distances, 64 pixels against the picture:"
          f" {spearmanr(pairs(X, rows), pairs(Y, rows))[0]:.3f}")
    cx = np.array([X[y == d].mean(0) for d in range(10)])
    cy = np.array([Y[y == d].mean(0) for d in range(10)])
    upper = np.array([(i, j) for i in range(10) for j in range(i + 1, 10)])
    rho = spearmanr(pairs(cx, upper), pairs(cy, upper))[0]
    print(f"rank correlation of the 45 distances between digit centres: {rho:.3f}")
    spread_x = np.array([np.sqrt(((X[y == d] - cx[d]) ** 2).sum(1).mean()) for d in range(10)])
    spread_y = np.array([np.sqrt(((Y[y == d] - cy[d]) ** 2).sum(1).mean()) for d in range(10)])
    print("digit  spread in pixels  spread in the picture")
    for d in (int(spread_x.argmin()), int(spread_x.argmax())):
        print(f"{d:5d} {spread_x[d]:16.1f} {spread_y[d]:20.1f}")
    print(f"largest / smallest spread: pixels {spread_x.max() / spread_x.min():.2f},"
          f" picture {spread_y.max() / spread_y.min():.2f}")

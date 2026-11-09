import numpy as np
from sklearn.datasets import load_digits


def pca(X):
    """Centre the columns, then the SVD: rows of Vt are the directions, S**2 / (n - 1) their variances."""
    mean = X.mean(0)
    U, S, Vt = np.linalg.svd(X - mean, full_matrices=False)
    return mean, S, Vt


if __name__ == "__main__":
    X, y = load_digits(return_X_y=True)  # bundled with scikit-learn: 1797 images of 8 x 8 pixels
    mean, S, Vt = pca(X)
    share = S**2 / (S**2).sum()
    print(f"{X.shape[0]} rows, {X.shape[1]} columns; singular values: {S.size}")
    print("share of variance, first 10 components:", np.round(share[:10], 3).tolist())
    for k in (2, 10, 30):
        print(f"first {k:2d} components keep {share[:k].sum():.3f} of the variance")

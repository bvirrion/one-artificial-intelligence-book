import time

import numpy as np
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE


def same_digit_share(Y, y):
    """Share of points whose nearest neighbour in the picture has the same label."""
    d = ((Y[:, None] - Y[None]) ** 2).sum(-1)
    np.fill_diagonal(d, np.inf)
    return float(np.mean(y[d.argmin(1)] == y))


if __name__ == "__main__":
    X, y = load_digits(return_X_y=True)
    start = time.perf_counter()
    model = TSNE(2, perplexity=30, random_state=0)  # Barnes-Hut, initialised by PCA
    Y = model.fit_transform(X)
    print(f"t-SNE on {len(X)} digits: {time.perf_counter() - start:.1f} s on the author's laptop, one thread")
    print(f"KL {model.kl_divergence_:.4f}; nearest neighbour in the picture has the same digit for"
          f" {same_digit_share(Y, y):.3f} of the points")

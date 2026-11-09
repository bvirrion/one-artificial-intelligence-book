import numpy as np
from sklearn.manifold import TSNE


def nearest_gap(Y):
    """Median distance to the nearest neighbour, divided by the median distance between all points."""
    d = np.sqrt(((Y[:, None] - Y[None]) ** 2).sum(-1))
    np.fill_diagonal(d, np.inf)
    return float(np.median(d.min(1)) / np.median(d[np.isfinite(d)]))


if __name__ == "__main__":
    X = np.random.default_rng(0).normal(size=(500, 10))  # generated: one round Gaussian cloud, no groups
    flat = np.random.default_rng(1).normal(size=(500, 2))  # what a picture of a structureless cloud looks like
    print(f"a 2-D Gaussian cloud of 500 points: nearest-neighbour distance / typical distance {nearest_gap(flat):.3f}")
    for perplexity in (2, 30):
        Y = TSNE(2, perplexity=perplexity, random_state=0).fit_transform(X)
        print(f"t-SNE, perplexity {perplexity:2d}: nearest-neighbour distance / typical distance {nearest_gap(Y):.3f}")

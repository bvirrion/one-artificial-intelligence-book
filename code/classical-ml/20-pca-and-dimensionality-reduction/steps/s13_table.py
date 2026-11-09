import time

import numpy as np
from s01_pca import pca
from s10_distances import pairs
from scipy.stats import spearmanr
from sklearn.datasets import load_digits
from sklearn.manifold import TSNE, trustworthiness
from umap import UMAP


def run_pca(X):
    mean, S, Vt = pca(X)
    return (X - mean) @ Vt[:2].T


METHODS = {"PCA": run_pca, "t-SNE": lambda X: TSNE(2, perplexity=30, random_state=0).fit_transform(X),
           "UMAP": lambda X: UMAP(random_state=0, n_jobs=1).fit_transform(X)}

if __name__ == "__main__":
    X, y = load_digits(return_X_y=True)
    UMAP(random_state=0, n_jobs=1).fit_transform(X[:200])  # a warm-up run: the first call compiles UMAP's code
    rows = np.random.default_rng(0).integers(0, len(X), (20000, 2))
    print("method  trustworthiness (10 neighbours)  rank corr. of distances  seconds (author's laptop, one thread)")
    for name, method in METHODS.items():
        start = time.perf_counter()
        Y = method(X)
        seconds = time.perf_counter() - start
        rho = spearmanr(pairs(X, rows), pairs(Y, rows))[0]
        print(f"{name:6s} {trustworthiness(X, Y, n_neighbors=10):20.3f} {rho:24.3f} {seconds:16.2f}")

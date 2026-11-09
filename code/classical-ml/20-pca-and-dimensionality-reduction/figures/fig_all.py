"""Figure data for chapter 20: explained variance, reconstructions, t-SNE perplexities, three maps, noise."""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "steps"))
OUT = HERE.parents[2] / "figdata" / "classical-ml" / HERE.name
OUT.mkdir(parents=True, exist_ok=True)

from s01_pca import pca  # noqa: E402
from s03_reconstruct import reconstruct  # noqa: E402
from sklearn.datasets import load_digits  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from umap import UMAP  # noqa: E402

X, y = load_digits(return_X_y=True)


def save(name, columns, header, fmt):
    np.savetxt(OUT / name, np.c_[tuple(columns)], delimiter=",", header=header, comments="", fmt=fmt)


def variance():
    mean, S, Vt = pca(X)
    share = S**2 / (S**2).sum()
    save("variance.csv", [np.arange(1, 65), share, np.cumsum(share)], "k,share,cumulative", ["%d", "%.5f", "%.5f"])


def images():
    """Row 0 of the digits as the 8 x 8 original and its reconstructions; y counts from the top row down."""
    mean, S, Vt = pca(X)
    rows = []
    for k in (2, 10, 30, 64):
        image = reconstruct(X[:1], mean, Vt, k)[0].reshape(8, 8)
        rows += [(k, c, 7 - r, image[r, c]) for r in range(8) for c in range(8)]
    for k in (2, 10, 30, 64):
        part = [row for row in rows if row[0] == k]
        save(f"image_{k}.csv", np.array(part)[:, 1:].T, "x,y,v", ["%d", "%d", "%.3f"])


def maps():
    for p in (5, 30, 100):
        Y = TSNE(2, perplexity=p, random_state=0).fit_transform(X)
        save(f"tsne_{p}.csv", [Y[:, 0], Y[:, 1], y], "x,y,label", ["%.3f", "%.3f", "%d"])
    mean, S, Vt = pca(X)
    Z = (X - mean) @ Vt[:2].T
    save("pca.csv", [Z[:, 0], Z[:, 1], y], "x,y,label", ["%.3f", "%.3f", "%d"])
    U = UMAP(random_state=0, n_jobs=1).fit_transform(X)
    save("umap.csv", [U[:, 0], U[:, 1], y], "x,y,label", ["%.3f", "%.3f", "%d"])


def noise():
    N = np.random.default_rng(0).normal(size=(500, 10))  # the cloud of s11
    for p in (2, 30):
        Y = TSNE(2, perplexity=p, random_state=0).fit_transform(N)
        save(f"noise_{p}.csv", [Y[:, 0], Y[:, 1]], "x,y", "%.3f")


if __name__ == "__main__":
    variance()
    images()
    maps()
    noise()

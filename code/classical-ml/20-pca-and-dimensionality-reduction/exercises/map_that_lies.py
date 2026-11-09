"""Weekend problem: five generated groups at known distances; what PCA, t-SNE and UMAP draw."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps"))
from s01_pca import pca  # noqa: E402
from sklearn.manifold import TSNE  # noqa: E402
from umap import UMAP  # noqa: E402

POSITIONS = [0.0, 10.0, 20.0, 50.0, 100.0]  # centres along the first of 20 axes
SPREADS = [1.0, 1.0, 1.0, 1.0, 5.0]  # the last group is five times wider


def groups(n=100, seed=0):
    rng = np.random.default_rng(seed)
    centres = np.zeros((5, 20))
    centres[:, 0] = POSITIONS
    labels = np.repeat(np.arange(5), n)
    X = centres[labels] + rng.normal(size=(5 * n, 20)) * np.array(SPREADS)[labels, None]
    return X, labels, centres


def summary(Y, labels):
    c = np.array([Y[labels == g].mean(0) for g in range(5)])
    upper = np.triu_indices(5, 1)
    drawn = np.sqrt(((c[:, None] - c[None]) ** 2).sum(-1))[upper]
    spread = [np.sqrt(((Y[labels == g] - c[g]) ** 2).sum(1).mean()) for g in range(5)]
    return drawn, spread[4] / spread[0]


def run(name, X, seed=0):
    if name == "PCA":
        mean, S, Vt = pca(X)
        return (X - mean) @ Vt[:2].T
    if name == "t-SNE":
        return TSNE(2, perplexity=30, random_state=seed).fit_transform(X)
    return UMAP(random_state=seed, n_jobs=1).fit_transform(X)


def main():
    X, labels, centres = groups()
    true, true_ratio = summary(X, labels)
    out = {"true": ([round(float(d), 1) for d in true], round(float(true_ratio), 2))}
    for name in ("PCA", "t-SNE", "UMAP"):
        drawn, ratio = summary(run(name, X), labels)
        out[name] = (round(float(np.corrcoef(true, drawn)[0, 1]), 3), round(float(ratio), 2),
                     round(float(drawn[0] / drawn[3]), 3))  # groups 0-1 against 0-4: true ratio 0.1
    return out




def wider():
    """Question 17: a larger neighbourhood for both methods."""
    X, labels, _ = groups()
    true, _ = summary(X, labels)
    out = {}
    for name, Y in (("t-SNE, perplexity 150", TSNE(2, perplexity=150, random_state=0).fit_transform(X)),
                    ("UMAP, 150 neighbours", UMAP(n_neighbors=150, random_state=0, n_jobs=1).fit_transform(X))):
        drawn, ratio = summary(Y, labels)
        out[name] = (round(float(np.corrcoef(true, drawn)[0, 1]), 3), round(float(ratio), 2),
                     round(float(drawn[0] / drawn[3]), 3))
    return out


if __name__ == "__main__":
    for key, value in {**main(), **wider()}.items():
        print(key, value)

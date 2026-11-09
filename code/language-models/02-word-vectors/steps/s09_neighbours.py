import numpy as np
import torch
from lab.runcache import cache_dir

svd = torch.load(cache_dir() / "lm02-svd.pt", weights_only=False)
sgns = torch.load(cache_dir() / "lm02-sgns.pt", weights_only=False)
vocab = svd["vocab"]
index = {w: i for i, w in enumerate(vocab)}


def unit(X):
    return X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-12)


SPACES = {"svd": unit(svd["U"] * svd["S"]), "sgns": unit(sgns["word"].numpy().astype(np.float64))}


def neighbours(X, word, k=5):
    scores = X @ X[index[word]]
    scores[index[word]] = -1
    return [vocab[i] for i in np.argsort(-scores)[:k]]


for word in ("heat", "protein", "acid", "price", "theorem", "river", "mitosis", "volcano", "bond", "cell"):
    for name, X in SPACES.items():
        print(f"{word:8} {name:4} {neighbours(X, word)}")

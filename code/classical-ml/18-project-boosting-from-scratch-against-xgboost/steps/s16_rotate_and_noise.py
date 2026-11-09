import numpy as np
from s02_binner_fixed import table
from s15_network import network, standardise, trees
from sklearn.metrics import roc_auc_score


def rotated(Xa, Xb, seed=0):
    """A random rotation of the standardised columns: every new column mixes all the old ones."""
    Xa, Xb = standardise(Xa, Xb)
    Q, _ = np.linalg.qr(np.random.default_rng(seed).normal(size=(Xa.shape[1], Xa.shape[1])))
    return Xa @ Q, Xb @ Q


def with_noise(Xa, Xb, k=20, seed=0):
    """k extra columns of pure noise."""
    rng = np.random.default_rng(seed)
    return np.c_[Xa, rng.normal(size=(len(Xa), k))], np.c_[Xb, rng.normal(size=(len(Xb), k))]


if __name__ == "__main__":
    X, y = table()
    Xa, Xb, ya, yb = X[:4000], X[4000:], y[:4000], y[4000:]
    print("table                  test AUC over 3 seeds, mean (lowest-highest)")
    print("                        network                 boosted trees")
    for name, (A, B) in (("as generated", (Xa, Xb)), ("rotated", rotated(Xa, Xb)),
                         ("plus 20 noise columns", with_noise(Xa, Xb))):
        cells = []
        for fit in (network, trees):
            s = [roc_auc_score(yb, fit(A, ya, B, seed=seed)[:, 1]) for seed in range(3)]
            cells.append(f"{np.mean(s):.4f} ({min(s):.4f}-{max(s):.4f})")
        print(f"{name:22s} {cells[0]:>24s} {cells[1]:>24s}")

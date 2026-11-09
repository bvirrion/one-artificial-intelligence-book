import numpy as np
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression


def digits():
    """scikit-learn's bundled 8 x 8 digits, pixels scaled to [0, 1]; 297 test rows, a pool of 1 500."""
    X, y = load_digits(return_X_y=True)
    order = np.random.default_rng(0).permutation(len(y))
    test, pool = order[:297], order[297:]
    return (X[pool] / 16, y[pool]), (X[test] / 16, y[test])


def stratified(y, per_class, seed):
    """Indices of per_class labelled rows of each digit, drawn at random."""
    rng = np.random.default_rng(seed)
    return np.concatenate([rng.choice(np.flatnonzero(y == c), per_class, replace=False) for c in range(10)])


def fit(X, y):
    return LogisticRegression(C=10, max_iter=2000).fit(X, y)


if __name__ == "__main__":
    (Xp, yp), (Xt, yt) = digits()
    print("labels   test accuracy over 10 draws: mean   sd")
    for per in (1, 2, 5, 10, 20, 50):
        accs = [fit(Xp[lab], yp[lab]).score(Xt, yt) for lab in (stratified(yp, per, s) for s in range(10))]
        print(f"{10 * per:6d}                                {np.mean(accs):.3f}  {np.std(accs):.3f}")
    print(f"{len(yp):6d}                                {fit(Xp, yp).score(Xt, yt):.3f}         (the whole pool)")

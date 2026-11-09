import lightgbm as lgb
import numpy as np
from sklearn.datasets import make_classification


def variance_gain(x, g, w, cut):
    """The paper's variance gain at one cut, with row weights: (sum w g)^2 / (sum w) on each side, over n."""
    left = x <= cut
    return float(((w * g)[left].sum() ** 2 / w[left].sum() + (w * g)[~left].sum() ** 2 / w[~left].sum()) / w.sum())


def goss(g, a, b, rng):
    """Keep the top a share by |g|; draw b times all rows from the rest; weight those by (1 - a) / b."""
    n = len(g)
    order = np.argsort(-np.abs(g))
    top, rest = order[: int(a * n)], order[int(a * n):]
    drawn = rng.choice(rest, int(b * n), replace=False)
    w = np.ones(n)
    w[drawn] = (1 - a) / b
    return np.r_[top, drawn], w


if __name__ == "__main__":
    # Generated: the gradients of a model after a few rounds and after many, when most rows are learned.
    X, y = make_classification(n_samples=20000, n_features=5, n_informative=3, flip_y=0.02, random_state=0)
    ones = np.ones(len(y))
    for rounds in (2, 300):
        model = lgb.LGBMClassifier(n_estimators=rounds, n_jobs=1, verbose=-1).fit(X, y)
        g = model.predict_proba(X)[:, 1] - y
        gains = [variance_gain(X[:, j], g, ones, np.median(X[:, j])) for j in range(5)]
        j = int(np.argmax(gains))
        x, cut, full = X[:, j], np.median(X[:, j]), gains[j]
        top = np.sort(np.abs(g))[-2000:].sum() / np.abs(g).sum()
        print(f"after {rounds} rounds: the top tenth of rows holds {top:.2f} of |g|; gain at a median cut {full:.2e}")
        for name in ("GOSS a=0.1, b=0.1", "random 20 percent"):
            e = []
            for seed in range(200):
                rng = np.random.default_rng(seed)
                used, w = goss(g, 0.1, 0.1, rng) if name[0] == "G" else (rng.choice(len(g), 4000, replace=False), ones)
                e.append(variance_gain(x[used], g[used], w[used], cut) - full)
            print(f"    {name:18s} 200 draws: error of the estimate, mean {np.mean(e):+.2e}, spread {np.std(e):.2e}")

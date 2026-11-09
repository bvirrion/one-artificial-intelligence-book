"""Weekend problem: the committee of mediocre experts. Variance of a forest's vote across training sets."""
import numpy as np
from sklearn.datasets import make_classification
from sklearn.tree import DecisionTreeClassifier


def pool(seed=0):
    """One large generated table; training sets are drawn from it, and the last 1000 rows are the test rows."""
    X, y = make_classification(n_samples=40000, n_features=20, n_informative=6, n_redundant=4,
                               flip_y=0.1, class_sep=0.8, random_state=seed)
    return X[:-1000], y[:-1000], X[-1000:], y[-1000:]


def forests(sets=20, trees=100, rows=1500, max_features=4, seed=0):
    """For each of `sets` fresh training sets, the 0/1 votes of `trees` bagged trees on the test rows."""
    X, y, Xt, yt = pool()
    rng = np.random.default_rng(seed)
    votes = np.zeros((sets, trees, len(yt)))
    for s in range(sets):
        pick = rng.choice(len(y), rows, replace=False)
        Xa, ya = X[pick], y[pick]
        for t in range(trees):
            boot = rng.integers(0, rows, rows)
            tree = DecisionTreeClassifier(max_features=max_features, random_state=int(rng.integers(1 << 30)))
            votes[s, t] = tree.fit(Xa[boot], ya[boot]).predict(Xt)
    return votes, yt


def floor(votes):
    """Per test row: a single tree's variance across training sets, and the correlation of two trees of one set."""
    sets, trees, _ = votes.shape
    sigma2 = votes.reshape(sets * trees, -1).var(axis=0).mean()
    centred = votes - votes.mean(axis=(0, 1), keepdims=True)
    same = np.einsum("stn,sun->n", centred, centred) - np.einsum("stn,stn->n", centred, centred)
    cov = same.mean() / (sets * trees * (trees - 1))
    return sigma2, cov / sigma2


def vote_variance(votes, b):
    """Variance across training sets of the share of the first b trees voting 1, averaged over test rows."""
    return votes[:, :b].mean(axis=1).var(axis=0).mean()


def accuracy_by_trees(votes, yt, bs):
    return [float(np.mean((votes[:, :b].mean(axis=1) > 0.5) == yt)) for b in bs]


def main(max_features=4):
    votes, yt = forests(max_features=max_features)
    sigma2, rho = floor(votes)
    bs = (1, 5, 25, 100)
    measured = [vote_variance(votes, b) for b in bs]
    formula = [rho * sigma2 + (1 - rho) * sigma2 / b for b in bs]
    curve = accuracy_by_trees(votes, yt, range(1, 101))
    enough = next(b for b in range(1, 101) if curve[-1] - curve[b - 1] < 0.001)  # within a tenth of a point
    return sigma2, rho, list(zip(bs, measured, formula, strict=True)), curve, enough


def small():
    """A quick version for the fast tests: 4 training sets of 10 trees."""
    votes, _ = forests(sets=4, trees=10, rows=500)
    return floor(votes)


if __name__ == "__main__":
    for m in (4, 20):
        sigma2, rho, rows, curve, enough = main(m)
        print(f"max_features {m}: sigma^2 {sigma2:.4f}, rho {rho:.3f}, floor {rho * sigma2:.4f}")
        for b, meas, form in rows:
            print(f"  {b:3d} trees: vote variance {meas:.4f}, formula {form:.4f}")
        print("  accuracy at 1, 10, 25, 50, 100 trees:", [round(curve[i - 1], 4) for i in (1, 10, 25, 50, 100)])
        print(f"  within a tenth of a point of 100 trees from {enough} trees")

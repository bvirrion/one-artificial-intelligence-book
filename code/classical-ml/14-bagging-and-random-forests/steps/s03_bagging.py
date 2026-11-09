import numpy as np
from s01_one_tree import table
from sklearn.tree import DecisionTreeClassifier


def bag(Xa, ya, trees, seed=0, **tree_args):
    """Fit each tree on a bootstrap sample of the rows; return the trees and the rows each one drew."""
    rng = np.random.default_rng(seed)
    fitted, drawn = [], []
    for t in range(trees):
        rows = rng.integers(0, len(ya), len(ya))
        fitted.append(DecisionTreeClassifier(random_state=t, **tree_args).fit(Xa[rows], ya[rows]))
        drawn.append(rows)
    return fitted, drawn


def vote(fitted, X):
    """The share of trees voting 1, for a two-class table."""
    return np.mean([tree.predict(X) for tree in fitted], axis=0)


if __name__ == "__main__":
    Xa, Xb, ya, yb = table()
    fitted, _ = bag(Xa, ya, 100)
    each = [tree.score(Xb, yb) for tree in fitted]
    votes = np.cumsum([tree.predict(Xb) for tree in fitted], axis=0) / np.arange(1, 101)[:, None]
    print(f"each tree on test: mean {np.mean(each):.3f}, best {np.max(each):.3f}")
    for b in (1, 5, 10, 25, 50, 100):
        print(f"{b:4d} trees voting: test {np.mean((votes[b - 1] > 0.5) == yb):.3f}")

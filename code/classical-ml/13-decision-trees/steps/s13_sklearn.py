import numpy as np
from s03_grow import grow
from s04_predict import leaves, predict
from s09_regression import best_cut
from sklearn.datasets import load_breast_cancer, load_wine
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor


def first_difference(node, tree, k, X, y):
    """Walk both trees together; at the first node where they ask different questions, return both Gini gains."""
    if "feature" not in node:
        return None
    pair = [(node["feature"], node["threshold"]), (tree.feature[k], tree.threshold[k])]
    if pair[0][0] != pair[1][0] or not np.isclose(pair[0][1], pair[1][1]):
        gini = lambda v: 1 - np.sum((np.bincount(v, minlength=3) / len(v)) ** 2)  # noqa: E731
        return [gini(y) - np.mean(X[:, j] <= t) * gini(y[X[:, j] <= t]) - np.mean(X[:, j] > t) * gini(y[X[:, j] > t])
                for j, t in pair]
    go = X[:, node["feature"]] <= node["threshold"]
    return (first_difference(node["left"], tree, tree.children_left[k], X[go], y[go])
            or first_difference(node["right"], tree, tree.children_right[k], X[~go], y[~go]))

for load in (load_wine, load_breast_cancer):
    X, y = load(return_X_y=True)
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
    ours = grow(Xa, ya, np.unique(y))
    theirs = DecisionTreeClassifier(random_state=0).fit(Xa, ya)
    again = DecisionTreeClassifier(random_state=1).fit(Xa, ya)  # same data, another order to try the columns in
    print(f"{load.__name__}")
    print(f"  root: ours column {ours['feature']} <= {ours['threshold']:.4f},"
          f" sklearn column {theirs.tree_.feature[0]} <= {theirs.tree_.threshold[0]:.4f}")
    print(f"  leaves: ours {leaves(ours)}, sklearn {theirs.get_n_leaves()}")
    same = np.mean(predict(ours, Xb, np.unique(y)) == theirs.predict(Xb))
    print(f"  equal test predictions: ours and sklearn {same:.3f},"
          f" sklearn and sklearn {np.mean(theirs.predict(Xb) == again.predict(Xb)):.3f}")
    gains = first_difference(ours, theirs.tree_, 0, Xa, ya)
    print(f"  first node where they differ: Gini gain ours {gains[0]:.4f}, sklearn {gains[1]:.4f}")

rng = np.random.default_rng(0)
x = rng.uniform(0, 6, 300)
y = np.sin(x) + rng.normal(0, 0.2, 300)
stump = DecisionTreeRegressor(max_depth=1).fit(x[:, None], y)
print(f"regression first cut: ours {best_cut(x, y)[0]:.4f}, sklearn {stump.tree_.threshold[0]:.4f}")

"""Exercise 6: a regression tree on the diabetes table, against a straight line."""
import numpy as np
from s09_regression import best_cut
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split


def grow(X, y, depth, min_rows=10):
    if depth == 0 or len(y) < min_rows:
        return y.mean()
    cuts = [best_cut(X[:, j], y) if len(np.unique(X[:, j])) > 1 else (None, -1.0) for j in range(X.shape[1])]
    j = int(np.argmax([gain for _, gain in cuts]))
    t = cuts[j][0]
    go = X[:, j] <= t
    return (j, t, grow(X[go], y[go], depth - 1, min_rows), grow(X[~go], y[~go], depth - 1, min_rows))


def predict(node, x):
    while isinstance(node, tuple):
        node = node[2] if x[node[0]] <= node[1] else node[3]
    return node


def r2(y, guess):
    return 1 - np.sum((y - guess) ** 2) / np.sum((y - y.mean()) ** 2)


def main():
    X, y = load_diabetes(return_X_y=True)
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.4, random_state=0)
    rows = []
    for depth in (1, 2, 3, 4, 6, 10):
        tree = grow(Xa, ya, depth)
        rows.append((depth, r2(ya, np.array([predict(tree, x) for x in Xa])),
                     r2(yb, np.array([predict(tree, x) for x in Xb]))))
    line = LinearRegression().fit(Xa, ya)
    return rows, r2(yb, line.predict(Xb))


if __name__ == "__main__":
    rows, line = main()
    for depth, a, b in rows:
        print(depth, round(a, 3), round(b, 3))
    print("line", round(line, 3))

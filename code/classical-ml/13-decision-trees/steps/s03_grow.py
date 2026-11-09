import numpy as np
from s02_split import best_split
from sklearn.datasets import load_wine


def grow(X, y, classes, depth=0, max_depth=None, min_rows=2):
    counts = np.array([np.sum(y == c) for c in classes])
    node = {"counts": counts}
    if (max_depth is not None and depth >= max_depth) or len(y) < min_rows or np.count_nonzero(counts) == 1:
        return node
    gain, j, threshold = best_split(X, y, classes)
    if j is None:  # no question separates these rows: identical inputs
        return node
    go = X[:, j] <= threshold
    node.update(feature=j, threshold=threshold,
                left=grow(X[go], y[go], classes, depth + 1, max_depth, min_rows),
                right=grow(X[~go], y[~go], classes, depth + 1, max_depth, min_rows))
    return node


def show(node, names, indent=""):
    if "feature" not in node:
        print(f"{indent}leaf {node['counts'].tolist()}")
        return
    print(f"{indent}{names[node['feature']]} <= {node['threshold']:.3f}  {node['counts'].tolist()}")
    show(node["left"], names, indent + "  ")
    show(node["right"], names, indent + "  ")


if __name__ == "__main__":
    data = load_wine()
    show(grow(data.data, data.target, np.unique(data.target), max_depth=2), data.feature_names)

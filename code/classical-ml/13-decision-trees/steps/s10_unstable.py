import numpy as np
from s03_grow import grow
from s04_predict import predict
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def top(node, names, depth=3):
    """The features of the first three levels, read left to right."""
    if "feature" not in node or depth == 0:
        return ()
    return (names[node["feature"]],) + top(node["left"], names, depth - 1) + top(node["right"], names, depth - 1)


data = load_breast_cancer()
Xa, Xb, ya, yb = train_test_split(data.data, data.target, test_size=0.4, random_state=0, stratify=data.target)
classes = np.unique(ya)
full = grow(Xa, ya, classes)
base = predict(full, Xb, classes)
shapes, moved, scores = set(), [], []
for drop in range(len(ya)):  # the same data, less one training row
    keep = np.arange(len(ya)) != drop
    tree = grow(Xa[keep], ya[keep], classes)
    guess = predict(tree, Xb, classes)
    shapes.add(top(tree, data.feature_names))
    moved.append(np.mean(guess != base))
    scores.append(np.mean(guess == yb))
print(f"{len(ya)} trees, each without one training row")
print(f"different first three levels: {len(shapes)}")
print(f"test rows whose prediction changes: mean {np.mean(moved):.3f}, worst {np.max(moved):.3f}")
print(f"test accuracy: all rows {np.mean(base == yb):.3f}, without one row from {min(scores):.3f} to {max(scores):.3f}")

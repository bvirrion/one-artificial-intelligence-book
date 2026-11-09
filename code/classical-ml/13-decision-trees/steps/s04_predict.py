import numpy as np
from s03_grow import grow
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split


def predict_one(node, x, classes):
    while "feature" in node:
        node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
    return classes[int(np.argmax(node["counts"]))]


def predict(node, X, classes):
    return np.array([predict_one(node, x, classes) for x in X])


def leaves(node):
    return 1 if "feature" not in node else leaves(node["left"]) + leaves(node["right"])


if __name__ == "__main__":
    X, y = load_wine(return_X_y=True)
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
    classes = np.unique(y)
    tree = grow(Xa, ya, classes)
    print(f"leaves {leaves(tree)}  train {np.mean(predict(tree, Xa, classes) == ya):.3f}"
          f"  test {np.mean(predict(tree, Xb, classes) == yb):.3f}")

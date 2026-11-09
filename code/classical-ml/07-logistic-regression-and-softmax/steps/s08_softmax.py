import numpy as np
from sklearn.datasets import load_digits


def softmax(scores):
    scores = scores - scores.max(axis=1, keepdims=True)
    exps = np.exp(scores)
    return exps / exps.sum(axis=1, keepdims=True)


def train_softmax(X, y, classes=10, epochs=40, batch=32, rate=0.1, seed=0):
    rng = np.random.default_rng(seed)
    W = np.zeros((X.shape[1], classes))
    target = np.eye(classes)[y]
    for _ in range(epochs):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch):
            pick = order[start : start + batch]
            error = softmax(X[pick] @ W) - target[pick]
            W -= rate * X[pick].T @ error / len(pick)
    return W


def digit_table():
    data = load_digits()
    order = np.random.default_rng(0).permutation(len(data.target))
    cut = 1400
    return data.data[order[:cut]] / 16, data.target[order[:cut]], data.data[order[cut:]] / 16, data.target[order[cut:]]


if __name__ == "__main__":
    X, y, X_new, y_new = digit_table()
    print("shapes: X", X.shape, " target", np.eye(10)[y].shape)
    W = train_softmax(X, y)
    print("W", W.shape, f" train accuracy {np.mean(np.argmax(X @ W, 1) == y):.3f}")
    print(f"test accuracy {np.mean(np.argmax(X_new @ W, 1) == y_new):.3f}")

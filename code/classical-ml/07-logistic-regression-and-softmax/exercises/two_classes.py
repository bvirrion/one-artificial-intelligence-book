"""Exercise 6: softmax on two classes is the sigmoid of the difference of the scores."""
import common  # noqa: F401
import numpy as np
from s01_blobs import blobs, sigmoid
from s08_softmax import softmax, train_softmax


def main():
    X, y = blobs()
    scores = np.random.default_rng(0).normal(0, 2, (100, 2))
    identity = np.abs(softmax(scores)[:, 1] - sigmoid(scores[:, 1] - scores[:, 0])).max()
    bias = np.column_stack([X, np.ones(len(y))])
    W = train_softmax(bias, y, classes=2, epochs=300)
    return float(identity), float(np.mean(np.argmax(bias @ W, 1) == y))


if __name__ == "__main__":
    gap, accuracy = main()
    print(f"identity gap {gap:.2e}, training accuracy {accuracy:.3f}")

"""Exercise 8: a linear classifier does not know a digit is a picture."""
import common  # noqa: F401
import numpy as np
from s08_softmax import digit_table, train_softmax


def main():
    X, y, X_new, y_new = digit_table()
    plain = np.mean(np.argmax(X_new @ train_softmax(X, y), 1) == y_new)
    order = np.random.default_rng(1).permutation(64)
    mixed = np.mean(np.argmax(X_new[:, order] @ train_softmax(X[:, order], y), 1) == y_new)
    return float(plain), float(mixed)


if __name__ == "__main__":
    a, b = main()
    print(f"pixels in place {a:.4f}; pixels shuffled {b:.4f}")

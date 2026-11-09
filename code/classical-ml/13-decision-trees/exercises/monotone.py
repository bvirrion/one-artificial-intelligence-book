"""Exercise 3: a tree is blind to affine maps of a column, and nearly blind to other increasing maps."""
import numpy as np
from s03_grow import grow
from s04_predict import predict
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split


def main():
    X, y = load_breast_cancer(return_X_y=True)
    Xa, Xb, ya, yb = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
    classes = np.unique(y)
    base = predict(grow(Xa, ya, classes), Xb, classes)
    out = {}
    for name, f in (("affine", lambda v: 1000 * v - 7), ("log", np.log1p), ("cube", lambda v: v**3)):
        guess = predict(grow(f(Xa), ya, classes), f(Xb), classes)
        out[name] = float(np.mean(guess == base))
    return out


if __name__ == "__main__":
    print(main())

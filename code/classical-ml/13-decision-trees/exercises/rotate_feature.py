"""Exercise 7: one new column, x + y, against the rotated boundaries of the step."""
import numpy as np
from s03_grow import grow
from s04_predict import leaves, predict
from s12_rotated import table


def main():
    rows = []
    for angle in (0, 30, 45):
        Xa, ya = table(angle, 1000, 0)
        Xb, yb = table(angle, 5000, 1)
        out = [angle]
        for extra in (False, True):
            A = np.c_[Xa, Xa.sum(axis=1)] if extra else Xa
            B = np.c_[Xb, Xb.sum(axis=1)] if extra else Xb
            tree = grow(A, ya, np.array([0, 1]))
            out += [leaves(tree), float(np.mean(predict(tree, B, np.array([0, 1])) == yb))]
        rows.append(tuple(out))
    return rows


if __name__ == "__main__":
    for row in main():
        print(row)

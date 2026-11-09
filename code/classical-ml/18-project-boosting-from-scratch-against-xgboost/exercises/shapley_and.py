"""Exercise 5: a tree that is an AND of two symmetric features, and the Shapley axioms."""
import numpy as np
from s10_shapley import shapley, value


def main():
    # x0 < 0.5 ? 0 : (x1 < 0.5 ? 0 : 1), each branch holding a quarter of 400 rows
    tree = {"split": "f0", "split_condition": 0.5, "cover": 400, "children": [
        {"leaf": 0.0, "cover": 200},
        {"split": "f1", "split_condition": 0.5, "cover": 200, "children": [
            {"leaf": 0.0, "cover": 100}, {"leaf": 1.0, "cover": 100}]}]}
    out = {}
    for x in ([1, 1, 0, 0], [1, 0, 0, 0], [0, 0, 0, 0]):
        phi = shapley(tree, np.array(x, dtype=float))
        out[tuple(x)] = (np.round(phi, 4).tolist(), round(float(value(tree, x, set()) + phi.sum()), 4),
                         value(tree, x, {0, 1, 2, 3}))
    return out


if __name__ == "__main__":
    for x, row in main().items():
        print(x, row)

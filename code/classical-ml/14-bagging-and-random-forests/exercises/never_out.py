"""Exercise 3: rows that no tree leaves out, for a small forest."""
import numpy as np
from s01_one_tree import table
from s03_bagging import bag


def main():
    Xa, _, ya, _ = table()
    rows = []
    for trees in (5, 10, 20):
        _, drawn = bag(Xa, ya, trees, max_depth=1)
        out_somewhere = np.zeros(len(ya), bool)
        for picked in drawn:
            out = np.ones(len(ya), bool)
            out[picked] = False
            out_somewhere |= out
        rows.append((trees, float(1 - out_somewhere.mean()), (1 - np.exp(-1)) ** trees))
    return rows


if __name__ == "__main__":
    for row in main():
        print(row)

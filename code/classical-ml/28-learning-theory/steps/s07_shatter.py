from itertools import product

import numpy as np
from scipy.optimize import linprog


def interval_can(x, labels):
    """An interval keeps exactly the positives iff no negative lies between the outermost positives."""
    pos = x[labels == 1]
    return len(pos) == 0 or not np.any((x >= pos.min()) & (x <= pos.max()) & (labels == 0))


def rectangle_can(P, labels):
    """An axis-aligned rectangle keeps exactly the positives iff their bounding box holds no negative."""
    pos = P[labels == 1]
    if len(pos) == 0:
        return True
    inside = np.all((P >= pos.min(0)) & (P <= pos.max(0)), axis=1)
    return not np.any(inside & (labels == 0))


def halfplane_can(P, labels):
    """A line separates the labels iff some (w, b) has s_i (w . p_i + b) >= 1 for all i: a linear program."""
    s = np.where(labels == 1, 1.0, -1.0)
    A = -s[:, None] * np.c_[P, np.ones(len(P))]
    return linprog(np.zeros(3), A_ub=A, b_ub=-np.ones(len(P)), bounds=[(None, None)] * 3).status == 0


def shattered(points, can):
    """Every one of the 2^n labelings must be produced by some rule of the class."""
    return all(can(points, np.array(lab)) for lab in product((0, 1), repeat=len(points)))


if __name__ == "__main__":
    print("intervals, 2 points:", shattered(np.array([1.0, 2.0]), interval_can))
    print("intervals, 3 points:", shattered(np.array([1.0, 2.0, 3.0]), interval_can))
    print("half-planes, 3 points in a triangle:", shattered(np.array([[0, 0], [1, 0], [0, 1.0]]), halfplane_can))
    square = np.array([[0, 0], [1, 0], [0, 1], [1, 1.0]])
    print("half-planes, 4 points in a square:  ", shattered(square, halfplane_can))
    diamond = np.array([[0, 1], [1, 0], [0, -1], [-1, 0.0]])
    print("rectangles, 4 points in a diamond:  ", shattered(diamond, rectangle_can))
    print("rectangles, 4 points in a square:   ", shattered(square, rectangle_can))
